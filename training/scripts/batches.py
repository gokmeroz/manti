"""Prepare bounded, independent SimpleStories streams for CPU training checks."""

from array import array
from dataclasses import replace
import json
import math
from pathlib import Path
import random

from training.model.config import prototype
from training.tokenizer.bpe import Tokenizer
from training.tokenizer.train import FROZEN, ROOT, sha256_file, verify_split

DEFAULT = ROOT / "training/configs/step32.json"


def settings(path=DEFAULT):
    """Reject incompatible recipes before reading stories or allocating tensors."""
    cfg = json.loads(Path(path).read_text())
    fixed = dict(version=1, device="cpu", precision="float32", optimizer="AdamW",
                 schedule="cosine")
    if any(cfg[key] != value for key, value in fixed.items()):
        raise ValueError("unsupported training recipe")
    for key in ("sequence_length", "train_stories", "validation_stories", "batch_size",
                "accumulation", "token_budget", "validation_interval", "checkpoint_interval"):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"invalid {key}")
    if "train_probe_windows" in cfg:
        size = cfg["train_probe_windows"]
        if type(size) is not int or size <= 0:
            raise ValueError("invalid training probe size")
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**63:
        raise ValueError("invalid seed")
    if not 0 <= cfg["min_lr"] <= cfg["learning_rate"] < math.inf or cfg["learning_rate"] == 0:
        raise ValueError("invalid learning rate")
    if len(cfg["betas"]) != 2 or not all(0 <= b < 1 for b in cfg["betas"]):
        raise ValueError("invalid AdamW betas")
    if not (0 < cfg["epsilon"] < math.inf and 0 <= cfg["weight_decay"] < math.inf):
        raise ValueError("invalid AdamW settings")

    # An update consumes complete, equally sized microbatches. Never overshoot.
    model = replace(prototype(), **cfg["model_overrides"])
    if cfg["sequence_length"] > model.max_position_embeddings:
        raise ValueError("sequence exceeds context")
    tokens = cfg["sequence_length"] * cfg["batch_size"] * cfg["accumulation"]
    if cfg["token_budget"] % tokens:
        raise ValueError("token budget must cover whole updates")
    return cfg, model, cfg["token_budget"] // tokens


def packed(rows, tokenizer, count, *, compact=False):
    """Concatenate framed stories in file order, rejecting a short input."""
    # The frozen 4K vocabulary fits in unsigned shorts. Keep only one
    # decoded story at a time alongside the packed prefix.
    ids = array("H") if compact else []
    for _ in range(count):
        line = next(rows, None)
        if line is None:
            raise ValueError("requested more stories than the split contains")
        ids.extend(tokenizer.encode(json.loads(line)["text"], bos=True, eos=True))
    return ids


def streams(cfg, model):
    """Verify only train and validation. Bind their hashes to the checkpoint."""
    record = ROOT / "benchmarks/results/2026-12-25_step30_tokenizer.json"
    digest = json.loads(record.read_text())["tokenizer"]["sha256"]
    if sha256_file(FROZEN) != digest:
        raise ValueError("tokenizer differs from Step 30")
    tokenizer = Tokenizer.from_file(FROZEN)
    if (len(tokenizer), tokenizer.bos_id, tokenizer.eos_id) != (
            model.vocab_size, model.bos_token_id, model.eos_token_id):
        raise ValueError("model vocabulary differs from tokenizer")

    hashes = {"tokenizer": digest}
    data = {}
    for split in ("train", "validation"):
        source = verify_split(split)
        hashes[split] = source["sha256"]
        with source["path"].open(encoding="utf-8") as rows:
            data[split] = packed(rows, tokenizer, cfg[split + "_stories"],
                                 compact="train_probe_windows" in cfg)
    return data, hashes


class Windows:
    """Shuffle full training windows once per epoch with an isolated RNG."""

    def __init__(self, ids, length, seed):
        self.ids = ids
        self.length = length
        # Adjacent rows share one boundary ID so every retained target occurs once.
        self.order = list(range((len(ids) - 1) // length))
        if not self.order:
            raise ValueError("training split needs at least one complete window")
        self.rng = random.Random(seed)
        self.cursor = 0
        self.rng.shuffle(self.order)

    def take(self, count):
        """Continue into a new shuffle if a batch straddles two epochs."""
        rows = []
        for _ in range(count):
            if self.cursor == len(self.order):
                self.rng.shuffle(self.order)
                self.cursor = 0
            start = self.order[self.cursor] * self.length
            rows.append(self.ids[start:start + self.length + 1])
            self.cursor += 1
        return rows

    def state(self):
        """Snapshot the next row and generator without storing corpus text."""
        return dict(order=self.order.copy(), cursor=self.cursor, rng=self.rng.getstate())

    def restore(self, state):
        """Restore the current permutation and all future epoch shuffles."""
        if sorted(state["order"]) != list(range(len(self.order))) or not (
                0 <= state["cursor"] <= len(self.order)):
            raise ValueError("invalid window position")
        self.order = state["order"].copy()
        self.cursor = state["cursor"]
        self.rng.setstate(state["rng"])
