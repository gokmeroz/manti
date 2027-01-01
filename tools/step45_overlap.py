"""Audit the Step 45 pair budget offline and print JSON without source text.

Read the saved survey, chosen mix, protected prompts and cached training
files for sources with reported matches. No downloads or split changes.
"""
import json

from step45_survey import (BUILDERS, CONTEXT, NEAR_THRESHOLD, PROMPT_NGRAM,
                           ROOT, TOKENIZER, PromptIndex, parquet_rows, sha256_file, split_of)


def matched_lengths(key, source, index, tokenizer):
    """Count each matched document once even if it contains multiple prompts."""
    builder, columns = BUILDERS[key]
    matches = []
    for entry in source["files"]:
        if split_of(entry["path"]) != "train":
            continue
        path = ROOT / "data/step45/raw" / source["repo"].replace("/", "__") / entry["path"]
        if sha256_file(path) != entry["sha256"]:
            raise ValueError(f"unexpected local input for {key}")
        # Only SQuAD and OASST2 have hits in this survey. Both use parquet.
        for _, text in builder(parquet_rows(path, columns), "train"):
            hits = index.scan(text)
            if hits:
                length = len(tokenizer.encode(text, add_special_tokens=False).ids) + 2
                matches.append({"prompts": sorted(hits), "framed_tokens": length})
    return matches


def audit():
    """Apply the survey's fit test before subtracting copies from the planned cap."""
    from tokenizers import Tokenizer

    mix_path = ROOT / "benchmarks/configs/step45_mix.json"
    mix = json.loads(mix_path.read_text())
    record_path = ROOT / mix["record"]
    record = json.loads(record_path.read_text())
    protected = record["protected_prompts"]
    prompts = ROOT / protected["file"]
    if (sha256_file(prompts) != protected["sha256"] or
            sha256_file(TOKENIZER) != record["tokenizer"]["sha256"] or
            protected["window_words"] != PROMPT_NGRAM or protected["threshold"] != NEAR_THRESHOLD or
            record["context_positions"] != CONTEXT):
        raise ValueError("inputs differ from the original survey")
    index = PromptIndex((c["id"], c["prompt"]) for c in json.loads(prompts.read_text())["cases"])
    tokenizer = Tokenizer.from_file(str(TOKENIZER))

    # Use the archived totals for unaffected sources. Do not extrapolate
    # these counts to another tokenizer or a later held-out split.
    pairs = {}
    for item in mix["plans"][mix["chosen"]]["sources"]:
        if item["kind"] != "pair":
            continue
        key = item["source"]
        source = record["sources"][key]
        train = source["splits"]["train"]
        expected = train["prompt_overlap"]["documents"]
        hits = matched_lengths(key, source, index, tokenizer) if expected else []
        if len(hits) != expected:
            raise ValueError(f"overlap count changed for {key}")
        removed = sum(h["framed_tokens"] for h in hits if h["framed_tokens"] <= CONTEXT)
        remaining = train["fit_framed_tokens"] - removed
        pairs[key] = {"matches": hits, "remaining_framed_tokens": remaining,
                      "shortfall": max(0, item["targets"] - mix["max_epochs"] * remaining)}
    return {"step": 45, "plan": mix["chosen"], "mix_sha256": sha256_file(mix_path),
            "survey_sha256": sha256_file(record_path), "before_dolly_holdout": True,
            "pairs": pairs, "remaining_framed_tokens": sum(p["remaining_framed_tokens"] for p in pairs.values()),
            "shortfall": sum(p["shortfall"] for p in pairs.values())}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
