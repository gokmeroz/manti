"""Check local Step 33 checkpoints, replay validation and print a JSON report."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from .batches import FROZEN, Tokenizer, settings, streams
from .check_resume import compare
from .pilot import CONFIG
from .train import Decoder, evaluate


@torch.no_grad()
def check(directory):
    """Verify final state and loss before sampling a fixed greedy continuation."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    path = directory / "full/latest.pt"
    parity = compare(path, directory / "split/latest.pt")
    state = torch.load(path, weights_only=True, map_location="cpu")
    cfg, architecture, steps = settings(CONFIG)
    data, hashes = streams(cfg, architecture)
    if state["step"] != steps or state["identity"] != dict(
            config=cfg, model_config=asdict(architecture), inputs=hashes,
            torch_version=str(torch.__version__)):
        raise ValueError("expected completed Step 33 checkpoints and matching inputs")

    # Recompute from the saved weights in a fresh model, without optimizer state.
    model = Decoder(architecture).eval()
    model.load_state_dict(state["model"])
    loss = evaluate(model, data["validation"], cfg["sequence_length"])
    if loss != state["history"][-1]["validation_loss"]:
        raise ValueError("reloaded validation loss differs")

    # Inspect actual greedy output. Stop at EOS or the short diagnostic budget.
    tokenizer = Tokenizer.from_file(FROZEN)
    prompt = "Once upon a time"
    ids = tokenizer.encode(prompt, bos=True)
    generated = []
    for _ in range(24):
        logits = model(torch.tensor([ids + generated]))[0, -1]
        token = logits.argmax().item()
        generated.append(token)
        if token == tokenizer.eos_id:
            break
    return dict(parity=parity, reloaded_validation_loss=loss, prompt=prompt,
                prompt_ids=ids, generated_ids=generated,
                continuation=tokenizer.decode(generated, skip_special=False).decode(
                    "utf-8", errors="backslashreplace"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(check(parser.parse_args().directory), indent=2))
