"""Print the Step 39 Markdown tables from committed PSP timings. No file writes."""

import json
from pathlib import Path
from statistics import median

RESULTS = Path(__file__).resolve().parents[1] / "benchmarks/results"
RECORD = RESULTS / "2026-12-28_psp3006_step39.json"


def spread(values, digits=6):
    """Show the median and both endpoints, keeping raw microseconds in the JSON."""
    return (f"{median(values):.{digits}f} ({min(values):.{digits}f}"
            f"–{max(values):.{digits}f})")


def tables(record, baseline):
    """Compare matching profiles and prompt lengths. Load and prefill are separate."""
    short = ["| Profile | Prompt | Prefill (s) | First token (s) | Step 36 tok/s | Step 39 tok/s | Speedup |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    long = ["| Profile | Positions | Forward sum (s) | Plus final pick (s) | Last three steps/s |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for profile in ("int8", "int4"):
        current = [t for t in record["trials"] if t["profile"] == profile]
        prior = [t for t in baseline["trials"] if t["profile"] == profile]
        if len(current) != 3 or len(prior) != 3:
            raise ValueError("expected three trials per profile in each record")
        for i, prompt in enumerate(record["prompts"]):
            rows = [t["prompts"][i] for t in current]
            prefill = [r["prefill_us"] / 1e6 for r in rows]
            first = [r["first_us"] / 1e6 for r in rows]
            # Both protocols time three additional predictions after the first.
            old = median(3e6 / t["prompts"][i]["decode_us"] for t in prior)
            rates = [3e6 / r["decode_us"] for r in rows]
            short.append(f"| {profile.upper()} | P{i+1} ({len(prompt)} IDs) | {spread(prefill)} "
                         f"| {spread(first)} | {old:.5f} | {spread(rates)} | {median(rates)/old:.3f}× |")

        # Each checkpoint is inside the same growing sequence. The final
        # prediction at the context limit is timed and discarded.
        for i, n in enumerate((32, 128, 256)):
            rows = [t["sweep"][i] for t in current]
            if any(r["positions"] != n for r in rows):
                raise ValueError("unexpected sweep order")
            forward = [r["forward_us"] / 1e6 for r in rows]
            pick = [r["plus_final_pick_us"] / 1e6 for r in rows]
            rates = [3e6 / r["last_three_us"] for r in rows]
            long.append(f"| {profile.upper()} | {n} | {spread(forward)} | {spread(pick)} "
                        f"| {spread(rates)} |")
    return "\n".join(short) + "\n\n" + "\n".join(long)


if __name__ == "__main__":
    record = json.loads(RECORD.read_text())
    print(tables(record, json.loads((RESULTS / record["baseline"]).read_text())))
