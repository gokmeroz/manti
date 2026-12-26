"""Verify local desktop artifacts and print Step 35 parity and quality JSON."""

import argparse
import copy
import json
import math
from pathlib import Path
import subprocess
import sys

import torch

from tools.export_manti import FROZEN, OUT, PROFILES, ROOT, digest, load, manifest, pieces
from training.scripts.batches import packed
from training.scripts.train import evaluate
from training.tokenizer.bpe import Tokenizer
from training.tokenizer.train import verify_split

# Use the Step 28 per-score FP32 tolerance for each native profile.
TOLERANCE = 1e-5


@torch.no_grad()
def reference(original, profile):
    """Independently simulate wire precision from the training parameters."""
    if profile == "fp32":
        return original
    model = copy.deepcopy(original)
    limit = {"int8": 127, "int4": 7}[profile]
    for param in model.parameters():
        if param.ndim == 1:
            continue  # RMSNorm stays dense.
        # All Step 34 row lengths divide evenly into blocks. Quantize the
        # shared table once. Match the stored scale before rounding codes.
        groups = param.view(-1, 32 if profile == "int4" else param.shape[1])
        peak = groups.abs().amax(dim=1, keepdim=True)
        scales = (peak.double() / limit).float()
        scales[peak == 0] = 1
        codes = (groups.double() / scales.double()).round().clamp(-limit, limit)
        groups.copy_(codes.float() * scales)
    return model


def verify_weights(model, profile, data):
    """Compare every on-disk value with the independent PyTorch reconstruction."""
    if sys.byteorder != "little":
        raise ValueError("this host-side tensor audit requires little-endian PyTorch")
    pos = 64  # Header fields and CRC are checked by the C reader.

    def take(count, dtype):
        """Borrow a bounded tensor span from the writable file buffer."""
        nonlocal pos
        result = torch.frombuffer(data, dtype=dtype, count=count, offset=pos)
        pos += result.element_size() * count
        return result

    # Walk the named parameters in native group order. Every matrix in
    # the Step 34 model has a whole number of 32-weight blocks per row.
    order = ["embedding", "attention_norm", "q", "k", "v", "o",
             "ffn_norm", "gate", "down", "up", "norm"]
    params = sorted(model.named_parameters(), key=lambda item: order.index(item[0].split(".")[-2]))
    for name, tensor in params:
        count = tensor.numel()
        if profile == "fp32" or tensor.ndim == 1:
            actual = take(count, torch.float32)
        elif profile == "int8":
            scales = take(tensor.shape[0], torch.float32)
            actual = take(count, torch.int8).view_as(tensor) * scales[:, None]
        else:
            if tensor.shape[1] % 32:
                raise ValueError("expected complete INT4 blocks")
            scales = take(count // 32, torch.float32)
            packed = take(count // 2, torch.uint8)
            codes = torch.stack((packed & 15, packed >> 4), dim=1).to(torch.int8)
            signed = (codes ^ 8) - 8
            actual = signed.view(-1, 32) * scales[:, None]
        if not torch.equal(actual.view_as(tensor), tensor):
            raise ValueError(f"{profile} reconstruction differs for {name}")
    if pos != len(data):
        raise ValueError("unused tensor bytes")
    return len(params)


@torch.no_grad()
def parity(model, tokenizer, native, examples, profile):
    """Check each causal row, then compare greedy IDs and full decoded bytes."""
    if native["eos"] != 1 or native["max_new_tokens"] != 4:
        raise ValueError("unexpected desktop generation settings")
    results = []
    for run, example in zip(native["runs"], examples, strict=True):
        ids = tokenizer.encode(example["prompt"], bos=True)
        if run["prompt"] != ids or ids != example["prompt_ids"]:
            raise ValueError("prompt differs from Step 34")
        expected = model(torch.tensor([ids])).flatten()
        actual = torch.tensor(run["logits"])
        torch.testing.assert_close(actual, expected, atol=TOLERANCE, rtol=TOLERANCE)
        for _ in range(4):
            ids.append(model(torch.tensor([ids]))[0, -1].argmax().item())
            if ids[-1] == tokenizer.eos_id:
                break
        text = tokenizer.decode(ids)
        new_ids = ids[len(run["prompt"]):]
        if profile == "fp32" and new_ids != example["generated_ids"][:4]:
            raise ValueError("FP32 differs from Step 34")
        if ids != run["ids"] or run["byte_count"] != len(text) or run["text_hex"] != text.hex():
            raise ValueError("native greedy IDs or decoded bytes differ")
        results.append(dict(prompt=run["prompt"], generated=new_ids, text_hex=text.hex(),
                            logits=expected.numel(), max_abs_error=(actual - expected).abs().max().item()))
    return results


def check(folder, app):
    """Score the exact Step 34 targets using independent PyTorch reconstructions."""
    original, record = load()
    previous = record["evaluation"]
    tokenizer = Tokenizer.from_file(FROZEN)
    table = pieces(tokenizer)
    if (folder / "manti.pieces").read_bytes() != table:
        raise ValueError("piece file mismatch")
    source = verify_split("evaluation")
    if source["sha256"] != previous["evaluation_sha256"]:
        raise ValueError("evaluation file mismatch")
    with source["path"].open(encoding="utf-8") as rows:
        ids = packed(rows, tokenizer, previous["stories"], compact=True)
    if len(ids) - 1 != previous["targets"]:
        raise ValueError("evaluation size mismatch")

    reports = {}
    for profile in PROFILES:
        path = folder / f"manti-{profile}.manti"
        sidecar = path.with_suffix(".json")
        data = bytearray(path.read_bytes())
        info = manifest(record, profile, data, table)
        if json.loads(sidecar.read_text()) != info:
            raise ValueError("manifest mismatch")
        native = json.loads(subprocess.check_output([app, "--json", path, folder / "manti.pieces"]))
        model = reference(original, profile)
        verified = verify_weights(model, profile, data)
        runs = parity(model, tokenizer, native, previous["examples"], profile)
        loss = evaluate(model, ids, record["recipe"]["sequence_length"])
        if profile == "fp32" and loss != previous["loss_nats"]:
            raise ValueError("FP32 evaluation differs from Step 34")
        reports[profile] = dict(tensors_verified=verified, manifest=info,
                                manifest_sha256=digest(sidecar.read_bytes()),
                                runs=runs, loss_nats=loss, perplexity=math.exp(loss),
                                delta_nats=loss - previous["loss_nats"])
    return dict(atol=TOLERANCE, rtol=TOLERANCE, evaluation_sha256=source["sha256"],
                stories=previous["stories"], targets=len(ids) - 1, profiles=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--app", type=Path, default=ROOT / "apps/manti-desktop/manti-run")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(check(args.out, args.app), indent=2, allow_nan=False))
