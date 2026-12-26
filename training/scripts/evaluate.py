"""Verify the completed Step 34 checkpoint and print held-out metrics and greedy examples."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import struct

import torch

from training.model.decoder import Decoder
from training.tokenizer.bpe import Tokenizer
from training.tokenizer.train import FROZEN, ROOT, sha256_file, verify_split
from .batches import packed, settings, streams
from .train import evaluate

CONFIG = ROOT / "training/configs/step34.json"
PLAN = CONFIG.with_name("step34-evaluation.json")


def weight_digest(model):
    """Hash unique FP32 parameters in name order independently of archive metadata."""
    digest = hashlib.sha256()
    for name, param in sorted(model.named_parameters()):
        # Prefix each row-major tensor with a NUL-terminated name and shape.
        digest.update(f"{name}\0{list(param.shape)}\0".encode("ascii"))
        for chunk in param.detach().flatten().split(65536):
            digest.update(struct.pack(f"<{chunk.numel()}f", *chunk.tolist()))
    return digest.hexdigest()


@torch.no_grad()
def greedy(model, tokenizer, prompt, budget):
    """Start at BOS and stop at EOS or the fixed budget, never dropping context."""
    ids = tokenizer.encode(prompt, bos=True)
    if budget <= 0 or len(ids) + budget > model.config.max_position_embeddings:
        raise ValueError("invalid generation budget for this prompt")
    generated = []
    for _ in range(budget):
        scores = model(torch.tensor([ids + generated]))[0, -1]
        if not torch.isfinite(scores).all():
            raise FloatingPointError("non-finite prompt logits")
        token = scores.argmax().item()
        generated.append(token)
        if token == tokenizer.eos_id:
            break
    # Preserve IDs even when a final byte sequence is incomplete.
    text = tokenizer.decode(generated, skip_special=False)
    return dict(prompt=prompt, prompt_ids=ids, generated_ids=generated,
                continuation=text.decode("utf-8", errors="backslashreplace"),
                stop="eos" if generated[-1] == tokenizer.eos_id else "budget")


def verified_model(state, recipe, hashes, validation):
    """Require the preselected final update and exact validation replay."""
    cfg, architecture, steps = recipe
    expected = dict(config=cfg, model_config=asdict(architecture), inputs=hashes,
                    torch_version=str(torch.__version__))
    if state["identity"] != expected or state["step"] != steps:
        raise ValueError("expected the completed run and matching inputs")
    last = state["history"][-1]
    if last["step"] != steps or last["tokens"] != cfg["token_budget"]:
        raise ValueError("incomplete training history")
    model = Decoder(architecture).eval()
    model.load_state_dict(state["model"])
    if evaluate(model, validation, cfg["sequence_length"]) != last["validation_loss"]:
        raise ValueError("reloaded validation loss differs")
    return model


def report(path):
    """Verify training provenance before opening any reserved evaluation text."""
    recipe = settings(CONFIG)
    cfg, architecture, _ = recipe
    plan = json.loads(PLAN.read_text())
    data, hashes = streams(cfg, architecture)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = verified_model(state, recipe, hashes, data["validation"])
    del data, state

    # Score every next-token target in the selected prefix, including its tail.
    tokenizer = Tokenizer.from_file(FROZEN)
    source = verify_split("evaluation")
    with source["path"].open(encoding="utf-8") as rows:
        ids = packed(rows, tokenizer, plan["evaluation_stories"], compact=True)
    nll = evaluate(model, ids, cfg["sequence_length"])
    examples = [greedy(model, tokenizer, prompt, plan["max_new_tokens"])
                for prompt in plan["prompts"]]
    return dict(checkpoint_bytes=path.stat().st_size, checkpoint_sha256=sha256_file(path),
                weights_sha256=weight_digest(model), inputs_sha256=hashes,
                evaluation_sha256=source["sha256"], stories=plan["evaluation_stories"],
                targets=len(ids) - 1, loss_nats=nll, perplexity=math.exp(nll),
                examples=examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    # Match the single-thread CPU policy used when logging validation.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(report(args.checkpoint), allow_nan=False, indent=2))
