"""Time disposable CPU training on Step 46 inputs. Print JSON, never save weights."""

import argparse
from dataclasses import asdict, replace
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.model.config import prototype
from training.tokenizer.bpe import Tokenizer

REFERENCE = ROOT / "benchmarks/results/2027-01-01_step46_tokenizers.json"
VOCABS = (4096, 8192)
BATCH, CONTEXT = 2, 256
WIDTH = BATCH * CONTEXT
WARMUP, LIMIT, SECONDS = 2, 16, 300
SEED = 47
BYTES_PER_SOURCE = 2420
ADAM = dict(lr=0.0005, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)


def verify(path, expected):
    """Stream the pinned file so the corpus never has to fit in memory."""
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError(f"Step 46 hash mismatch for {path.name}")


def sample(rows, sources, budget):
    """Take equal UTF-8 byte budgets in file order, trimming incomplete characters."""
    remaining = dict.fromkeys(sources, budget)
    texts = []
    for line in rows:
        row = json.loads(line)
        key = row["source"]
        if not remaining[key]:
            continue
        raw = row["text"].encode()
        take = min(len(raw), remaining[key])
        text = raw[:take].decode(errors="ignore")
        if text:
            texts.append(text)
        remaining[key] -= take
        if not any(remaining.values()):
            return texts
    raise ValueError("incomplete training sample")


def prepare():
    """Bind both token streams to one training-only sample before launching workers."""
    ref = json.loads(REFERENCE.read_text())
    train = ref["corpus"]["train"]
    path = ROOT / "data/step46/corpus/train.jsonl"
    verify(path, train["sha256"])
    with path.open("rb") as rows:
        texts = sample(rows, train["sources"], BYTES_PER_SOURCE)
    source = dict(train_sha256=train["sha256"], rows=len(texts),
                  bytes_per_source_cap=BYTES_PER_SOURCE,
                  source_bytes=sum(len(t.encode()) for t in texts),
                  sample_sha256=hashlib.sha256(json.dumps(texts).encode()).hexdigest())

    candidates = {}
    streams = {}
    for vocab, entry in zip(VOCABS, ref["tokenizers"][1:], strict=True):
        path = ROOT / entry["path"]
        verify(path, entry["sha256"])
        tok = Tokenizer.from_file(path)
        cfg = replace(prototype(), vocab_size=vocab)
        if (len(tok), tok.bos_id, tok.eos_id) != (vocab, cfg.bos_token_id, cfg.eos_token_id):
            raise ValueError("incompatible tokenizer")
        ids = [i for text in texts for i in tok.encode(text, bos=True, eos=True)]
        targets = len(ids) - 1
        steps = math.ceil(targets / WIDTH)
        if not WARMUP <= steps <= LIMIT:
            raise ValueError(f"sample needs {steps} updates")
        streams[vocab] = ids
        candidates[vocab] = dict(sha256=entry["sha256"], parameters=cfg.parameter_count(),
                                 targets=targets, updates=steps, padding=steps*WIDTH-targets)
    return source, candidates, streams


def batches(ids):
    """Shift once across the stream. Ignore only padded labels in cross entropy."""
    for start in range(0, len(ids)-1, WIDTH):
        window = ids[start:start+WIDTH+1]
        pad = [0] * (WIDTH+1-len(window))
        yield window[:-1] + pad, window[1:] + [-100] * len(pad)


def worker(vocab, ids):
    """Measure one CPU process including optimizer state in its lifetime peak RSS."""
    import resource
    import torch
    from training.model.decoder import Decoder

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    cfg = replace(prototype(), vocab_size=vocab)
    model = Decoder(cfg)
    if sum(p.numel() for p in model.parameters()) != cfg.parameter_count():
        raise ValueError("unexpected parameter count")
    optimizer = torch.optim.AdamW(model.parameters(), **ADAM)
    data = [(torch.tensor(x).view(BATCH, CONTEXT), torch.tensor(y))
            for x, y in batches(ids)]
    if not WARMUP <= len(data) <= LIMIT:
        raise ValueError("outside pilot budget")

    # Replay the first two batches for warm-up. Time only synchronous CPU updates.
    timings = []
    for x, y in data[:WARMUP] + data:
        start = time.perf_counter_ns()
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y)
        if not math.isfinite(loss.item()):
            raise ValueError("nonfinite training loss")
        loss.backward()
        optimizer.step()
        timings.append(time.perf_counter_ns() - start)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(vocab=vocab, torch=torch.__version__, warmup_ns=timings[:WARMUP],
                update_ns=timings[WARMUP:], peak_rss_bytes=rss * (1 if sys.platform == "darwin" else 1024))


def rates(timings, targets, size):
    """Divide real targets and original bytes by the same measured wall time."""
    seconds = sum(timings) / 1e9
    return dict(seconds=seconds, targets_s=targets/seconds, source_bytes_s=size/seconds)


def pilot():
    """Alternate order across three pairs. Kill a stalled worker at the shared deadline."""
    deadline = time.monotonic() + SECONDS
    source, candidates, streams = prepare()
    if sys.platform not in ("darwin", "linux"):
        raise ValueError("RSS units only supported on macOS and Linux")
    cpu = (subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
           if sys.platform == "darwin" else platform.processor())
    trials = []
    for vocab in VOCABS + VOCABS[::-1] + VOCABS:
        result = subprocess.run(
            [sys.executable, "-I", "-B", __file__, "--worker", str(vocab)],
            input=json.dumps(streams[vocab]), text=True, stdout=subprocess.PIPE,
            check=True, timeout=deadline-time.monotonic())
        trial = json.loads(result.stdout)
        trial.update(rates(trial["update_ns"], candidates[vocab]["targets"], source["source_bytes"]))
        trials.append(trial)

    # Each median is over full trials, not the individual updates.
    for vocab, info in candidates.items():
        group = [t for t in trials if t["vocab"] == vocab]
        info["median"] = {key: statistics.median(t[key] for t in group)
                          for key in ("seconds", "targets_s", "source_bytes_s", "peak_rss_bytes")}
    return dict(step=47, date=date.today().isoformat(), cpu=cpu, platform=platform.platform(),
                python=platform.python_version(), threads=1, precision="float32", seed=SEED,
                decoder_base=asdict(prototype()), adamw=ADAM, batch=BATCH, context=CONTEXT,
                warmup=WARMUP, max_updates=LIMIT, deadline_s=SECONDS,
                memory="getrusage(RUSAGE_SELF).ru_maxrss converted to bytes",
                source=source, candidates=candidates, trials=trials)


if __name__ == "__main__":
    # No training by default. Only the parent supplies a worker's token stream.
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--worker", type=int, choices=VOCABS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        output = worker(args.worker, json.load(sys.stdin))
    elif args.prepare:
        output = prepare()[:2]
    else:
        output = pilot()
    print(json.dumps(output, indent=2, allow_nan=False))
