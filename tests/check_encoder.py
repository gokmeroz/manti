"""Compare frozen validation bytes with native IDs and print desktop metrics as JSON."""

import json
import os
import platform
import shlex
import statistics
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from test_model import ROOT, build_runner

sys.path.insert(0, str(ROOT))
from tools.export_merges import FROZEN, OUT, SHA256, digest, merges
from training.tokenizer.bpe import Tokenizer


def frames(inputs):
    """Prefix each raw input with its host uint32 length, preserving embedded NULs."""
    return b"".join(struct.pack("=I", len(raw)) + raw for raw in inputs)


def run(runner, table, inputs, benchmark=False):
    """Require a clean native exit and one complete response per input."""
    args = [runner, table, str(table.stat().st_size), "4096"]
    if benchmark:
        args.append("--bench")
    result = subprocess.run(args, input=frames(inputs), capture_output=True, check=True)
    if result.stderr:
        raise RuntimeError(result.stderr)
    lines = result.stdout.splitlines()
    if len(lines) != len(inputs) + 2 * benchmark:
        raise ValueError("wrong response count")
    return lines


def main():
    """Pin the split, compare every position and measure the standalone C process."""
    results = ROOT / "benchmarks/results"
    expected = json.loads((results / "2026-12-25_step29_simplestories.json").read_text())
    split = expected["outputs"]["validation"]
    path = ROOT / "data/simplestories/splits/validation.jsonl"
    table = OUT / "manti.merges"
    if digest(path.read_bytes()) != split["sha256"] or table.read_bytes() != merges():
        raise ValueError("validation or merge table mismatch")
    with path.open(encoding="utf-8") as stream:
        stories = [json.loads(line)["text"].encode() for line in stream]
    if len(stories) != split["stories"]:
        raise ValueError("wrong validation count")

    # Five independent opens. Only the final process receives the full split.
    with tempfile.TemporaryDirectory() as folder:
        runner = build_runner(folder, "tests/encoder_runner.c", ["-O2"])
        times = [int(run(runner, table, [], True)[0]) for _ in range(4)]
        lines = run(runner, table, stories, True)
        times.append(int(lines.pop(0)))
        rss = int(lines.pop())

    tokenizer = Tokenizer.from_file(FROZEN)
    total = over = 0
    for number, (raw, line) in enumerate(zip(stories, lines, strict=True), 1):
        ids = tokenizer.encode(raw)
        if list(map(int, line.split())) != ids:
            raise ValueError(f"ID mismatch on validation line {number}")
        total += len(ids)
        over += len(ids) > 256

    # ru_maxrss includes the runner and system libraries. Scratch and table
    # bytes below isolate the encoder's live allocation requests.
    compiler = shlex.split(os.getenv("CC", "cc"))
    sources = ["runtime/include/manti/encoder.h", "runtime/src/encoder.c",
               "runtime/src/crc.h", "tools/export_merges.py", "tests/check_encoder.py",
               "tests/encoder_runner.c", "training/tokenizer/bpe.py", "tests/test_encoder.py"]
    print(json.dumps(dict(
        step=37, issue=80, platform=platform.platform(), python=platform.python_version(),
        compiler=subprocess.check_output([*compiler, "--version"], text=True).splitlines()[0],
        optimization="-O2", sanitized=bool(os.getenv("MANTI_SANITIZE")),
        source_sha256={name: digest((ROOT / name).read_bytes()) for name in sources},
        tokenizer_sha256=SHA256, validation_sha256=split["sha256"],
        table_sha256=digest(table.read_bytes()), table_bytes=table.stat().st_size,
        stories_matched=len(stories), ids_matched=total, stories_over_256_ids=over,
        load_ns=times, median_load_ns=statistics.median(times),
        peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        longest_input_bytes=max(map(len, stories)), peak_scratch_bytes=2 * max(map(len, stories))
    ), indent=2))


if __name__ == "__main__":
    main()
