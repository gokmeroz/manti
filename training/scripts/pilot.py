"""Run one Step 33 CPU segment, saving latest.pt and a local measurement JSON."""

import argparse
import json
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter

from .batches import ROOT, settings, streams

CONFIG = ROOT / "training/configs/step33.json"


def peak_bytes(value, system):
    """Convert getrusage peak resident set units only on supported platforms."""
    if system == "darwin":
        return value
    if system == "linux":
        return value * 1024
    raise ValueError("unknown peak RSS units")


def summarize(rows, targets):
    """Use total elapsed update time for throughput, including the first update."""
    seconds = [row["seconds"] for row in rows]
    if not seconds or min(seconds) <= 0:
        raise ValueError("expected positive update durations")
    norms = [row["gradient_l2"] for row in rows]
    tokens = len(rows) * targets
    rate = tokens / sum(seconds)
    return dict(targets=tokens, update_seconds=sum(seconds), targets_per_second=rate,
                median_update_seconds=statistics.median(seconds),
                min_update_seconds=min(seconds), max_update_seconds=max(seconds),
                min_gradient_l2=min(norms), median_gradient_l2=statistics.median(norms),
                max_gradient_l2=max(norms), hours_per_million_targets=1e6 / rate / 3600)


def main():
    """Run fresh or resume in a separate process so each peak covers one segment."""
    import resource
    import torch
    from .train import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    # Include verification, packing, setup, validation and writes in wall time.
    started = perf_counter()
    recipe = settings(CONFIG)
    cfg, model, steps = recipe
    data, hashes = streams(cfg, model)
    rows = []
    result = run(recipe, data, hashes, args.out, resume=args.resume,
                 stop_after=args.stop_after, observations=rows)
    elapsed = perf_counter() - started
    peak = peak_bytes(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, sys.platform)
    summary = summarize(rows, cfg["token_budget"] // steps)

    # Keep timing and memory out of the checkpoint so exact replay is testable.
    report = dict(python=platform.python_version(), torch=str(torch.__version__),
                  platform=platform.platform(), threads=torch.get_num_threads(),
                  inputs_sha256=hashes, resumed=args.resume, wall_seconds=elapsed,
                  peak_rss_bytes=peak, checkpoint_bytes=(args.out / "latest.pt").stat().st_size,
                  summary=summary, result=result, updates=rows)
    path = args.out / f"through-{result['step']}.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
