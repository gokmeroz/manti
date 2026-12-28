"""Check six local exports against saved prompts and print Step 38 desktop evidence."""

import hashlib
import json
import os
import platform
import shlex
import statistics
import subprocess
import sys
import tempfile

from test_model import ROOT, build_runner

RESULTS = ROOT / "benchmarks/results"


def digest(path):
    """Identify the exact bytes used in the comparison."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    """Resolve each model and vocabulary against committed desktop manifests."""
    step35 = json.loads((RESULTS / "2026-12-26_step35_desktop.json").read_text())
    for profile, record in step35["profiles"].items():
        folder = ROOT / "models/manti-v0.1"
        meta = record["manifest"]
        yield ("manti-" + profile, folder / meta["file"], folder / meta["pieces"]["file"],
               meta["sha256"], meta["pieces"]["sha256"], record["runs"], 2097152)

    for profile, date, suffix, label in [
        ("fp32", "19", "", "stories260k"), ("int8", "23", "-int8", "int8"),
        ("int4", "24", "-int4", "int4")
    ]:
        folder = ROOT / "models/stories260K"
        base = f"2026-12-{date}_desktop"
        meta = json.loads((RESULTS / f"{base}_{label}.json").read_text())["manifest"]
        name = base + suffix.replace("-", "_") + "_prompts.json"
        runs = json.loads((RESULTS / name).read_text())["runs"]
        yield ("stories260K-" + profile, folder / f"stories260K{suffix}.manti",
               folder / "tok512.bin", meta["sha256"], meta["tokenizer_sha256"],
               runs, 2 * 5 * 512 * 32 * 4)


def check(runner, model, vocab, runs, kv_bytes):
    """Check fixed prompts and time a final row with and without a populated cache."""
    def probe(*args):
        """A native assertion, sanitizer diagnostic or size mismatch fails the run."""
        proc = subprocess.run([runner, model, *map(str, args)], capture_output=True,
                              text=True, check=True)
        result = json.loads(proc.stdout)
        if proc.stderr or result.pop("kv_bytes") != kv_bytes:
            raise ValueError((model, proc.stderr, result))
        return result

    prompts = []
    for ref in runs:
        actual = probe(vocab, *ref["prompt"])
        ids = ref["ids"] if "ids" in ref else ref["prompt"] + ref["generated"]
        if actual["ids"] != ids or actual["text_hex"] != ref["text_hex"]:
            raise ValueError((model, actual, ref["prompt"]))
        prompts.append(dict(prompt=ref["prompt"], **actual))

    # Repeat the first prompt as deterministic input, including its BOS.
    # The lengths include the final token. Never time a sanitizer build.
    timings = []
    if not os.getenv("MANTI_SANITIZE"):
        for n in (32, 128, 256):
            trials = [probe("--time", n, *runs[0]["prompt"]) for _ in range(3)]
            cached = [trial["cached_ns"] for trial in trials]
            full = [trial["full_ns"] for trial in trials]
            timings.append(dict(tokens=n, cached_ns=cached, full_ns=full,
                                median_cached_ns=statistics.median(cached),
                                median_full_ns=statistics.median(full),
                                max_error=max(t["max_error"] for t in trials)))
    return dict(kv_bytes=kv_bytes, prompts=prompts, timings=timings)


def main():
    """Build in temporary storage. Keep weights, logits and generated binaries local."""
    cc = shlex.split(os.getenv("CC", "cc"))
    sources = ["runtime/include/manti/decoder.h", "runtime/src/decoder.c",
               "runtime/src/attention_row.h", "runtime/kernels/scalar/attention.c",
               "tests/cache_runner.c", "tests/check_cache.py"]
    profiles = {}
    with tempfile.TemporaryDirectory() as temp:
        runner = build_runner(temp, "tests/cache_runner.c", ["-O2"])
        for name, model, vocab, weights, pieces, runs, size in inputs():
            if digest(model) != weights or digest(vocab) != pieces:
                raise ValueError(f"artifact mismatch for {name}")
            profiles[name] = dict(model_sha256=weights, vocab_sha256=pieces,
                                  **check(runner, model, vocab, runs, size))
            print(name, "passed", file=sys.stderr, flush=True)
    print(json.dumps(dict(step=38, issue=81, platform=platform.platform(),
                          compiler=subprocess.check_output([*cc, "--version"], text=True).splitlines()[0],
                          flags="-O2 -std=c99 -ffp-contract=off",
                          sanitized=bool(os.getenv("MANTI_SANITIZE")),
                          tolerance="1e-5 * (1 + abs(full))",
                          source_sha256={p: digest(ROOT / p) for p in sources},
                          profiles=profiles), indent=2))


if __name__ == "__main__":
    main()
