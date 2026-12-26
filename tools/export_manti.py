"""Export the pinned Step 34 checkpoint locally or rebuild and verify its artifacts."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import struct

from tools.stories260k import digest, pack, quantize
from training.model.config import prototype
from training.tokenizer.bpe import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "benchmarks/results/2026-12-26_step34_checkpoint.json"
CHECKPOINT = ROOT / "data/runs/step34/run/latest.pt"
FROZEN = ROOT / "training/tokenizer/manti-v0.1/tokenizer.json"
OUT = ROOT / "models/manti-v0.1"
PROFILES = {"fp32": 1, "int8": 2, "int4": 3}


def pieces(tokenizer):
    """MP01 stores raw byte spans for IDs 2..4095. BOS and EOS have no bytes."""
    if (len(tokenizer), tokenizer.bos_id, tokenizer.eos_id) != (4096, 0, 1):
        raise ValueError("unexpected vocabulary")
    data = bytearray(b"MP01")
    for i in range(2, len(tokenizer)):
        raw = tokenizer.token_bytes(i)
        if not 1 <= len(raw) <= 15:
            raise ValueError("invalid piece length")
        data.append(len(raw))
        data.extend(raw)
    return bytes(data)


def load():
    """Check both file identities before deserialization, then verify unique weights."""
    import torch
    from training.model.decoder import Decoder
    from training.scripts.evaluate import weight_digest
    from training.tokenizer.train import sha256_file

    record = json.loads(RECORD.read_text())
    expected = record["evaluation"]
    cfg = prototype()
    if (sha256_file(CHECKPOINT) != expected["checkpoint_sha256"] or
            sha256_file(FROZEN) != expected["inputs_sha256"]["tokenizer"] or
            asdict(cfg) != record["model"]):
        raise ValueError("Step 34 checkpoint, tokenizer or architecture mismatch")
    state = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    model = Decoder(cfg).eval()
    model.load_state_dict(state["model"])
    if weight_digest(model) != expected["weights_sha256"]:
        raise ValueError("unexpected model weights")
    return model, record


def serialize(model):
    """Emit ADR 0001 projection groups, each in layer order, with one tied table."""
    cfg = model.config
    if (cfg.rms_norm_eps != 1e-5 or cfg.rope_theta != 10000 or
            model.embedding.weight is not model.lm_head.weight):
        raise ValueError("unsupported native decoder")
    payload = bytearray()

    def append(layer):
        """Bound temporary lists while writing explicitly little-endian FP32."""
        for chunk in layer.weight.detach().flatten().split(65536):
            payload.extend(struct.pack(f"<{chunk.numel()}f", *chunk.tolist()))

    append(model.embedding)
    for group in ("attention_norm", "q", "k", "v", "o", "ffn_norm", "gate", "down", "up"):
        for layer in model.layers:
            append(getattr(layer, group))
    append(model.norm)
    if len(payload) != 4 * cfg.parameter_count():
        raise ValueError("unexpected FP32 payload length")
    return payload


def artifact(payload, cfg, profile):
    """Apply exactly one of the existing weight-only wire profiles."""
    shape = (cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers,
             cfg.num_attention_heads, cfg.num_key_value_heads, cfg.vocab_size,
             cfg.max_position_embeddings)
    version = PROFILES[profile]
    if version != 1:
        payload = quantize(payload, shape, int4=version == 3)
    return pack(payload, version == 2, shape, int4=version == 3)


def manifest(record, profile, data, table):
    """Keep dataset attribution separate from the owner's pending weights license."""
    source = record["evaluation"]
    scales = {"fp32": None, "int8": "FP32 per row", "int4": "FP32 per 32 row weights"}
    return dict(schema_version=1, format_version=PROFILES[profile],
                model="manti-v0.1", source="Step 34", source_revision=digest(RECORD.read_bytes()),
                checkpoint_sha256=source["checkpoint_sha256"], weights_sha256=source["weights_sha256"],
                license="NOASSERTION", distribution="local only, owner review pending",
                dataset=record["dataset"], dataset_revision=record["revision"], dataset_license="MIT",
                architecture=record["model"], parameters=record["training"]["parameters"],
                tied_embeddings=True, matrices=profile.upper(), norms="FP32", scales=scales[profile],
                tokenizer_sha256=source["inputs_sha256"]["tokenizer"],
                pieces=dict(file="manti.pieces", format="MP01", bytes=len(table), sha256=digest(table)),
                file=f"manti-{profile}.manti", bytes=len(data), sha256=digest(data))


def export(folder, write):
    """Default to read-only verification. Only export into a new directory."""
    model, record = load()
    table = pieces(Tokenizer.from_file(FROZEN))
    payload = serialize(model)
    if write:
        folder.mkdir(parents=True)
        (folder / "manti.pieces").write_bytes(table)
    if (folder / "manti.pieces").read_bytes() != table:
        raise ValueError("piece table mismatch")
    for profile in PROFILES:
        data = artifact(payload, model.config, profile)
        info = manifest(record, profile, data, table)
        path = folder / info["file"]
        sidecar = path.with_suffix(".json")
        if write:
            path.write_bytes(data)
            sidecar.write_text(json.dumps(info, indent=2) + "\n")
        if path.read_bytes() != data or json.loads(sidecar.read_text()) != info:
            raise ValueError(f"{profile} deployment mismatch")
        print(profile, len(data), info["sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    export(args.out, args.export)
