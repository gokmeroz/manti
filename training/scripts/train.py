"""Run a versioned CPU recipe or resume it. Write local checkpoints and JSON metrics."""

import argparse
from dataclasses import asdict
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from .batches import DEFAULT, ROOT, Windows, settings, streams
from training.model.decoder import Decoder


def loss(model, rows, reduction="mean"):
    """Predict each next ID from the prefix ending one position earlier."""
    scores = model(rows[:, :-1])
    return F.cross_entropy(scores.transpose(1, 2), rows[:, 1:], reduction=reduction)


@torch.no_grad()
def evaluate(model, ids, length):
    """Average over targets, including a short final window, without advancing training."""
    training = model.training
    model.eval()
    try:
        total = 0.0
        for start in range(0, len(ids) - 1, length):
            row = torch.tensor([ids[start:start + length + 1]])
            total += loss(model, row, reduction="sum").item()
        if not math.isfinite(total) or len(ids) < 2:
            raise ValueError("invalid evaluation loss or empty stream")
        return total / (len(ids) - 1)
    finally:
        model.train(training)


def save(path, state):
    """Publish only a fully written update, preserving the previous file on failure."""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def run(recipe, data, hashes, directory, *, resume=False, stop_after=None, observations=None):
    """Train to an absolute update boundary. Early stops keep the original LR horizon."""
    cfg, architecture, steps = recipe
    end = steps if stop_after is None else stop_after
    if not 1 <= end <= steps:
        raise ValueError("stop must be within the configured budget")
    directory.mkdir(parents=True, exist_ok=resume)
    path = directory / "latest.pt"
    identity = dict(config=cfg, model_config=asdict(architecture), inputs=hashes,
                    torch_version=str(torch.__version__))

    # Only the CPU generator and the private shuffle RNG are used in this loop.
    torch.random.default_generator.manual_seed(cfg["seed"])
    length = cfg["sequence_length"]
    windows = Windows(data["train"], length, cfg["seed"])
    model = Decoder(architecture).to(device="cpu", dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                  betas=tuple(cfg["betas"]), eps=cfg["epsilon"],
                                  weight_decay=cfg["weight_decay"], foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=cfg["min_lr"])
    step = 0
    history = []

    # Restore after initialization so creating fresh parameters consumes no
    # randomness from the saved run. Only load local tensor/primitive state.
    if resume:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("checkpoint recipe, PyTorch version or inputs changed")
        step = state["step"]
        if not 0 <= step < end or state["schedule"]["last_epoch"] != step:
            raise ValueError("inconsistent or already completed update")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        windows.restore(state["windows"])
        torch.set_rng_state(state["cpu_rng"])
        history = state["history"]
        # Release the deserialized weight copy before the next forward pass.
        del state

    def measure():
        """Score a fixed training prefix and the entire validation sample."""
        # Large runs bound the probe cost independently of training corpus size.
        count = len(windows.order)
        retained = min(count, cfg.get("train_probe_windows", count)) * length
        history.append(dict(step=step, tokens=step * (cfg["token_budget"] // steps),
                            train_loss=evaluate(model, data["train"][:retained + 1], length),
                            validation_loss=evaluate(model, data["validation"], length)))

        if "train_probe_windows" in cfg:
            print(json.dumps(history[-1], allow_nan=False), file=sys.stderr, flush=True)

    if not resume:
        measure()
    while step < end:
        # All microbatches have the same target count. Their mean gradients
        # therefore give the mean over one complete optimizer update.
        # Time only update work. Keep measurements out of deterministic state.
        if observations is not None:
            started = perf_counter()
            batch_loss = 0.0
            lr = optimizer.param_groups[0]["lr"]
        optimizer.zero_grad(set_to_none=True)
        for _ in range(cfg["accumulation"]):
            rows = torch.tensor(windows.take(cfg["batch_size"]))
            objective = loss(model, rows) / cfg["accumulation"]
            if not torch.isfinite(objective):
                raise FloatingPointError("non-finite training loss")
            if observations is not None:
                batch_loss += objective.item()
            objective.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError("missing or non-finite gradient")
        if observations is not None:
            # Global L2 of the accumulated gradient before AdamW. No clipping.
            norm = torch.linalg.vector_norm(torch.stack([
                torch.linalg.vector_norm(p.grad) for p in model.parameters()
            ])).item()
            if not math.isfinite(norm):
                raise FloatingPointError("non-finite gradient norm")
        optimizer.step()
        schedule.step()
        step += 1
        if observations is not None:
            observations.append(dict(step=step, seconds=perf_counter() - started,
                                     loss=batch_loss, gradient_l2=norm, lr=lr))

        # Save after the update and any scheduled validation. A manual pause
        # never inserts an extra validation point into the resumed history.
        if step % cfg["validation_interval"] == 0 or step == steps:
            measure()
        if step % cfg["checkpoint_interval"] == 0 or step == end:
            save(path, dict(identity=identity, step=step, model=model.state_dict(),
                            optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                            cpu_rng=torch.get_rng_state(), windows=windows.state(),
                            history=history))

    return dict(step=step, parameters=sum(p.numel() for p in model.parameters()),
                train_targets=len(windows.order) * length,
                dropped_train_targets=len(data["train"]) - 1 - len(windows.order) * length,
                validation_targets=len(data["validation"]) - 1, history=history)


def main():
    """Read the two pinned split prefixes and print losses in nats per target."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, default=ROOT / "data/runs/step32")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()

    # Keep the CPU execution policy constant across fresh and resumed processes.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    recipe = settings(args.config)
    data, hashes = streams(*recipe[:2])
    result = run(recipe, data, hashes, args.out, resume=args.resume, stop_after=args.stop_after)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
