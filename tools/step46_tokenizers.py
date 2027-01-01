"""Build a mix corpus, train tokenizer candidates and compare them (Step 46).

The owner chose the standard plan of ADR 0011 and asked whether the v0.1
tokenizer, trained only on ASCII stories, should be replaced. This tool
answers with measurements, in three commands run from the repository root:

    # 1. Corpus: training text sampled from the standard plan plus
    #    held-out text the tokenizer never sees (about 1 GB, a few minutes).
    .venv/bin/python -I tools/step46_tokenizers.py corpus --out data/step46/corpus

    # 2. Train one candidate with the Step 30 settings (run twice to check
    #    that training repeats exactly).
    .venv/bin/python -I tools/step46_tokenizers.py train --corpus data/step46/corpus \\
        --vocab 4096 --out data/step46/mix4096/tokenizer.json

    # 3. Compare v0.1 and the candidates on the held-out text.
    .venv/bin/python -I tools/step46_tokenizers.py compare --corpus data/step46/corpus \\
        data/step46/mix4096/tokenizer.json data/step46/mix8192/tokenizer.json \\
        --repeat data/step46/mix4096-repeat/tokenizer.json data/step46/mix8192-repeat/tokenizer.json \\
        > benchmarks/results/2027-01-01_step46_tokenizers.json

Inputs: the verified Step 45 downloads (data/step45/raw), range reads of two
pinned Cosmopedia v2 shards, the Step 29 SimpleStories splits, the frozen
v0.1 tokenizer and the Step 44 prompts. Outputs: corpus JSONL files and
candidate tokenizers under data/ (ignored by Git), and a JSON record on
stdout from `compare`. Nothing is uploaded. No candidate is frozen here.

The corpus and the comparison contain no timings, so repeated runs on the
same inputs must give identical files and records.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "training" / "tokenizer"))

import bpe  # noqa: E402  (standard-library reference tokenizer)
import step45_survey as s45  # noqa: E402
from training.data.decontaminate import PromptIndex, words  # noqa: E402

FROZEN = ROOT / "training/tokenizer/manti-v0.1/tokenizer.json"
MIX = ROOT / "benchmarks/configs/step45_mix.json"
SPLITS = ROOT / "data/simplestories/splits"
CONTEXT = 256
WIDTH, NON_EMBEDDING = 384, 14948736  # 16,521,600 - 4,096 x 384 (ADR 0006)

# ---------------------------------------------------------------------------
# Held-out selection. A document's bucket depends only on its words and the
# salt, so reruns and reordered sources pick the same documents. Changing
# the salt or a share changes the corpus: write a new dated record.
# ---------------------------------------------------------------------------
SALT = b"manti-step46-holdout-v1"
HOLDOUT_PER_MILLE = {"wikipedia_simple": 10, "cosmopedia_khanacademy": 10, "dolly": 20}
SIMPLESTORIES_PER_MILLE = 145   # 90,000,000 planned targets / 621,922,890 framed tokens
V2_AUDIENCES = ("children", "young_children", "middle_school_students", "general")
V2_TRAIN_TARGET = 46303087      # standard plan targets for Cosmopedia v2
V2_HOLDOUT = ("cosmopedia-v2/train-00103-of-00104.parquet", 1176609391,
              "6f8325cce286fc90aa937c698d19be3c2468a58778ba4a9eaa3b7f5e2a8e3f64")
PAIR_SOURCES = ("squad", "nq_open", "boolq", "arc", "dolly", "oasst2")
DOCUMENT_SOURCES = ("simplestories", "wikipedia_simple", "cosmopedia_khanacademy", "cosmopedia_v2")
PARITY_SAMPLE = 500             # held-out examples per source checked against bpe.py


def bucket(text, salt=SALT):
    """Return a stable bucket in [0, 1000) from a document's normalized words.

    Words come from decontaminate.words, so case, punctuation and Unicode
    forms do not move a document between buckets.
    """
    key = " ".join(words(text)).encode("utf-8")
    digest = hashlib.sha256(salt + b"\0" + key).digest()
    return int.from_bytes(digest[:8], "big") % 1000


def held_out(source, text):
    """True if a document without an official split belongs to the holdout."""
    return bucket(text) < HOLDOUT_PER_MILLE[source]


def framed_length(tokenizer, text):
    """Tokens for BOS + text + EOS under a Hugging Face tokenizer."""
    return len(tokenizer.encode(text, add_special_tokens=False).ids) + 2


def load_hf(path):
    """Load a tokenizer.json that treats "<|bos|>" in text as ordinary bytes.

    This matches bpe.py and the C encoder, which add specials only by ID.
    """
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(path))
    tok.encode_special_tokens = True
    return tok


def sha256_file(path):
    """Stream large corpus files with the same digest routine as Step 45."""
    return s45.sha256_file(path)


def display_path(path):
    """Path as written in a record: relative to the repository, or from data/.

    Worktrees keep data/ in the root checkout, so a candidate may live
    outside ROOT. Recording from the data/ component onward keeps local
    home directories out of committed evidence.
    """
    path = Path(path).resolve()
    if path.is_relative_to(ROOT):
        return str(path.relative_to(ROOT))
    parts = path.parts
    if "data" in parts:
        return str(Path(*parts[len(parts) - parts[::-1].index("data") - 1:]))
    return path.name


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------
def source_rows(key, data_dir):
    """Return {split: rows} for a fully downloaded Step 45 source, verified."""
    source = next(s for s in s45.SOURCES if s["key"] == key)
    _, columns = s45.BUILDERS[key]
    rows_by_split = {}
    for path, size, sha in source["files"]:
        local = s45.fetch(source, path, size, sha, data_dir)
        if path.endswith(".jsonl"):
            with open(local, encoding="utf-8") as handle:
                rows = [json.loads(line) for line in handle if line.strip()]
        else:
            rows = list(s45.parquet_rows(local, columns))
        rows_by_split.setdefault(s45.split_of(path), []).extend(rows)
    return rows_by_split


def v2_documents(path, size, sha, stop_tokens, frozen):
    """Yield audience-filtered Cosmopedia v2 texts from one pinned shard.

    Row groups are read by HTTP range in file order. With stop_tokens the
    reader stops once the kept texts reach that many v0.1 framed tokens,
    the plan's share; otherwise only row group 0 is read. The shard's
    remote size must equal the pin (RangeFile checks it); the LFS SHA-256 is
    recorded but cannot be checked without reading the whole shard.
    """
    import pyarrow.parquet as pq
    source = next(s for s in s45.SOURCES if s["key"] == "cosmopedia_v2")
    parquet = pq.ParquetFile(s45.RangeFile(s45.file_url(source, path), size))
    total = 0
    groups = range(parquet.metadata.num_row_groups) if stop_tokens else range(1)
    for group in groups:
        for row in parquet.read_row_group(group, columns=["text", "audience"]).to_pylist():
            if row["audience"] in V2_AUDIENCES:
                yield row["text"]
                total += framed_length(frozen, row["text"])
                if stop_tokens and total >= stop_tokens:
                    return


class CorpusWriter:
    """Write JSONL rows and keep per-source counts, digests and drops.

    Each written line is {"source": key, "text": text}. A document that
    matches a protected Step 44 prompt is counted and not written, in both
    training and held-out files, so neither side carries public prompts.
    """

    def __init__(self, path, index):
        self.handle = open(path, "w", encoding="utf-8")
        self.path, self.index = path, index
        self.counts = {}

    def write(self, source, text, kind):
        """Write one document unless it matches a protected prompt."""
        entry = self.counts.setdefault(source, {"kind": kind, "documents": 0, "text_bytes": 0,
                                                "dropped_prompt_matches": 0})
        if self.index.scan(text):
            entry["dropped_prompt_matches"] += 1
            return
        entry["documents"] += 1
        entry["text_bytes"] += len(text.encode("utf-8"))
        self.handle.write(json.dumps({"source": source, "text": text}, ensure_ascii=False) + "\n")

    def close(self):
        """Flush the file before hashing the exact JSONL bytes used by later steps."""
        self.handle.close()
        return {"file": self.path.name, "sha256": sha256_file(self.path),
                "sources": dict(sorted(self.counts.items()))}


def cmd_corpus(args):
    """Write train.jsonl, holdout.jsonl and pairs_train.jsonl plus corpus.json.

    train.jsonl follows the standard plan: SimpleStories by bucket, all
    non-held-out Wikipedia and Khan Academy text, Cosmopedia v2 up to its
    planned tokens, and every training pair that fits 256 positions under
    v0.1 (the plan's own rule). holdout.jsonl has the official validation or
    test splits, the salted-hash holdouts, Step 29 validation stories and
    row group 0 of another Cosmopedia v2 shard. pairs_train.jsonl has every
    training pair, fitting or not, to count fits under each candidate.
    """
    out = Path(args.out)
    if any((out / name).exists() for name in ("train.jsonl", "holdout.jsonl",
                                               "pairs_train.jsonl", "corpus.json")):
        raise SystemExit("choose a fresh corpus directory to preserve the existing inputs")
    if sha256_file(FROZEN) != s45.TOKENIZER_SHA256:
        raise SystemExit("expected the frozen v0.1 tokenizer")
    out.mkdir(parents=True, exist_ok=True)
    frozen = load_hf(FROZEN)
    index = PromptIndex((c["id"], c["prompt"]) for c in json.loads(args.prompts.read_text())["cases"])
    train = CorpusWriter(out / "train.jsonl", index)
    holdout = CorpusWriter(out / "holdout.jsonl", index)
    pairs = CorpusWriter(out / "pairs_train.jsonl", index)

    # Stories: the Step 29 splits, checked against their Step 30 hashes.
    step30 = json.loads((ROOT / "benchmarks/results/2026-12-25_step30_tokenizer.json").read_text())
    for split, writer, keep in (("train", train, lambda t: bucket(t) < SIMPLESTORIES_PER_MILLE),
                                ("validation", holdout, lambda t: True)):
        path = args.splits / f"{split}.jsonl"
        if sha256_file(path) != step30["splits"][split]["sha256"]:
            raise SystemExit(f"{path}: SHA-256 differs from the Step 30 record")
        print(f"stories {split}", file=sys.stderr)
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                text = json.loads(line)["text"]
                if keep(text):
                    writer.write("simplestories", text, "document")

    # Encyclopedia and Khan Academy: everything, minus a salted holdout.
    for key in ("wikipedia_simple", "cosmopedia_khanacademy"):
        print(key, file=sys.stderr)
        for row in source_rows(key, args.data)["train"]:
            (holdout if held_out(key, row["text"]) else train).write(key, row["text"], "document")

    # Cosmopedia v2: the training shard up to the plan's tokens, and one
    # row group of the last shard as held-out text.
    print("cosmopedia_v2", file=sys.stderr)
    (path, size, sha), = next(s for s in s45.SOURCES if s["key"] == "cosmopedia_v2")["files"]
    for text in v2_documents(path, size, sha, V2_TRAIN_TARGET, frozen):
        train.write("cosmopedia_v2", text, "document")
    for text in v2_documents(*V2_HOLDOUT, None, frozen):
        holdout.write("cosmopedia_v2", text, "document")

    # Pairs: training examples by the plan's fit rule, all examples for fit
    # counting, and official held-out splits (Dolly by salted hash).
    for key in PAIR_SOURCES:
        print(key, file=sys.stderr)
        builder, _ = s45.BUILDERS[key]
        for split, rows in sorted(source_rows(key, args.data).items()):
            for _, text in builder(rows, split):
                if split != "train" or (key == "dolly" and held_out(key, text)):
                    holdout.write(key, text, "pair")
                    continue
                pairs.write(key, text, "pair")
                if framed_length(frozen, text) <= CONTEXT:
                    train.write(key, text, "pair")

    record = {"salt": SALT.decode(), "holdout_per_mille": HOLDOUT_PER_MILLE,
              "simplestories_per_mille": SIMPLESTORIES_PER_MILLE,
              "cosmopedia_v2": {"audiences": list(V2_AUDIENCES), "train_target_v01_tokens": V2_TRAIN_TARGET,
                                "train_shard": path, "holdout_shard": V2_HOLDOUT[0],
                                "holdout_shard_bytes": V2_HOLDOUT[1], "holdout_shard_sha256": V2_HOLDOUT[2]},
              "protected_prompts_sha256": sha256_file(args.prompts),
              "train": train.close(), "holdout": holdout.close(), "pairs_train": pairs.close()}
    (out / "corpus.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def corpus_texts(path):
    """Yield the text of each JSONL row in file order."""
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)["text"]


def cmd_train(args):
    """Train one byte-level BPE candidate with the Step 30 settings.

    Same pre-tokenizer (bpe.PATTERN, ASCII split rule), byte alphabet,
    specials and min_frequency as Step 30, so only the training text and
    vocabulary size differ. Keeping the ASCII split rule keeps the Step 37
    C encoder valid; only its table sizes would change.
    """
    import tokenizers as tk
    import train as step30
    out = Path(args.out)
    if out.exists() or out.resolve() == FROZEN.resolve():
        raise SystemExit("choose a new candidate file to preserve existing tokenizers")
    if tk.__version__ != "0.23.3":
        raise SystemExit("use tokenizers==0.23.3 for the Step 46 candidates")
    corpus = Path(args.corpus)
    meta = json.loads((corpus / "corpus.json").read_text())
    if sha256_file(corpus / "train.jsonl") != meta["train"]["sha256"]:
        raise SystemExit("training corpus differs from its manifest")
    tok = step30.new_tokenizer(tk)
    trainer = tk.trainers.BpeTrainer(vocab_size=args.vocab, min_frequency=0,
                                     special_tokens=list(bpe.SPECIAL_TOKENS),
                                     initial_alphabet=tk.pre_tokenizers.ByteLevel.alphabet(),
                                     show_progress=False)
    start = time.monotonic()
    tok.train_from_iterator(corpus_texts(Path(args.corpus) / "train.jsonl"), trainer)
    seconds = time.monotonic() - start
    if tok.get_vocab_size() != args.vocab:
        raise SystemExit(f"trained {tok.get_vocab_size()} tokens, expected {args.vocab}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out))
    bpe.Tokenizer.from_file(out)  # the reference must accept the file
    print(json.dumps({"vocab": args.vocab, "seconds": round(seconds, 1),
                      "sha256": sha256_file(out), "path": str(out)}, indent=1))


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
def parameters(vocab):
    """Decoder parameters at a vocabulary size, with tied embeddings (ADR 0006)."""
    return vocab * WIDTH + NON_EMBEDDING


def grouped(path):
    """Return {source: [texts]} from a corpus JSONL file, in file order."""
    groups = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            groups.setdefault(row["source"], []).append(row["text"])
    return groups


def disjoint_holdout(holdout, training_files):
    """Exclude whole-text matches against either training corpus, across sources.

    Index only the smaller holdout. Keep normalized word tuples for equality,
    so no approximate match or hash collision can discard a row. Also count
    byte-identical matches separately. Never write the texts into the report.
    """
    keys = {tuple(words(text)) for texts in holdout.values() for text in texts}
    raw = {text for texts in holdout.values() for text in texts}
    seen, exact = set(), set()
    for path in training_files:
        for text in corpus_texts(path):
            if text in raw:
                exact.add(text)
            key = tuple(words(text))
            if key in keys:
                seen.add(key)

    clean, audit = {}, {}
    for source, texts in sorted(holdout.items()):
        kept = [text for text in texts if tuple(words(text)) not in seen]
        if not kept:
            raise ValueError(f"no independent holdout rows for {source}")
        clean[source] = kept
        audit[source] = {"excluded": len(texts) - len(kept),
                         "exact": sum(text in exact for text in texts)}
    return clean, audit


def evaluate(path, holdout, pairs_train, shares):
    """Measure one tokenizer on held-out text and training pairs.

    For each held-out source: tokens per byte, and for pairs how many fit
    256 positions. For training pairs: how many fit, which sets the pair
    tokens available to the plan. bpe.py re-encodes the first PARITY_SAMPLE
    held-out texts of each source; any difference is counted. mix_* figures
    weight sources by the standard plan's target shares.
    """
    hf = load_hf(path)
    ref = bpe.Tokenizer.from_file(path)
    vocab = hf.get_vocab_size()
    result, used = {"holdout": {}, "pairs_train": {}}, set()
    mismatches = 0
    for source, texts in sorted(holdout.items()):
        encoded = hf.encode_batch(texts, add_special_tokens=False)
        data_bytes = tokens = fits = fit_tokens = 0
        for i, (text, enc) in enumerate(zip(texts, encoded)):
            n = len(enc.ids)
            used.update(enc.ids)
            data_bytes += len(text.encode("utf-8"))
            tokens += n
            if n + 2 <= CONTEXT:
                fits += 1
                fit_tokens += n + 2
            if i < PARITY_SAMPLE and ref.encode(text) != enc.ids:
                mismatches += 1
        entry = {"examples": len(texts), "text_bytes": data_bytes, "tokens": tokens,
                 "tokens_per_byte": round(tokens / data_bytes, 5)}
        if source in PAIR_SOURCES:
            entry.update({"fit_context": fits, "fit_framed_tokens": fit_tokens})
        result["holdout"][source] = entry
    for source, texts in sorted(pairs_train.items()):
        lengths = [len(e.ids) + 2 for e in hf.encode_batch(texts, add_special_tokens=False)]
        fitting = [n for n in lengths if n <= CONTEXT]
        result["pairs_train"][source] = {"examples": len(texts), "fit_context": len(fitting),
                                         "fit_framed_tokens": sum(fitting)}
    per_byte = {s: result["holdout"][s]["tokens_per_byte"] for s in shares}
    mix_tpb = sum(shares[s] * per_byte[s] for s in shares)
    # MP01 stores one length byte per ordinary piece. MB01 stores the
    # byte alphabet as uint16 IDs and each merge as three uint16 IDs.
    lengths = [len(ref.token_bytes(i)) for i in range(2, vocab)]
    longest = max(lengths)
    result.update({
        "path": display_path(path),
        "sha256": sha256_file(path), "vocab_size": vocab, "longest_token_bytes": longest,
        "mp01_bytes": 4 + len(lengths) + sum(lengths),
        "mb01_bytes": 4 + 256 * 2 + 6 * len(ref.ranks),
        "pieces_over_15_bytes": sum(n > 15 for n in lengths),
        "holdout_ids_used": len(used),
        "reference_mismatches": mismatches,
        "reference_checked": sum(min(len(t), PARITY_SAMPLE) for t in holdout.values()),
        # Share-weighted tokens per byte across the plan's sources.
        "mix_tokens_per_byte": round(mix_tpb, 5),
        # Text the fixed 330,432,000-target budget covers with these shares.
        "mix_text_bytes_per_budget": round(sum(shares[s] * 330432000 / per_byte[s] for s in shares)),
        "parameters": parameters(vocab),
        "embedding_share": round(vocab * WIDTH / parameters(vocab), 4),
        # Proxy only: parameters touched per byte of text, one pass per token.
        "parameters_per_text_byte": round(parameters(vocab) * mix_tpb),
    })
    return result


def plan_shares():
    """Standard-plan target shares, keyed by corpus source name, summing to 1."""
    mix = json.loads(MIX.read_text())
    plan = mix["plans"][mix["chosen"]]["sources"]
    total = sum(item["targets"] for item in plan)
    return {item["source"]: item["targets"] / total for item in plan}


def cmd_compare(args):
    """Compare v0.1 with each candidate and print the record."""
    corpus = Path(args.corpus)
    meta = json.loads((corpus / "corpus.json").read_text())
    for name in ("train", "holdout", "pairs_train"):
        if (meta[name]["file"] != f"{name}.jsonl" or
                sha256_file(corpus / f"{name}.jsonl") != meta[name]["sha256"]):
            raise SystemExit(f"{name} corpus file changed since corpus.json was written")
    # v0.1 used the full Step 29 training split. The mix used a subset.
    step30 = json.loads((ROOT / "benchmarks/results/2026-12-25_step30_tokenizer.json").read_text())
    baseline_train = args.splits / "train.jsonl"
    baseline_hash = step30["splits"]["train"]["sha256"]
    if sha256_file(baseline_train) != baseline_hash or sha256_file(FROZEN) != s45.TOKENIZER_SHA256:
        raise SystemExit("Step 30 inputs changed")
    if meta["protected_prompts_sha256"] != sha256_file(ROOT / "benchmarks/configs/step44.json"):
        raise SystemExit("corpus does not use the Step 44 prompts")
    holdout, audit = disjoint_holdout(grouped(corpus / "holdout.jsonl"),
                                      [corpus / "train.jsonl", baseline_train])
    pairs_train = grouped(corpus / "pairs_train.jsonl")
    shares = plan_shares()
    if len(args.repeat) not in (0, len(args.candidates)):
        raise SystemExit("give one --repeat file per candidate, or none")
    candidates = [FROZEN] + [Path(p) for p in args.candidates]
    record = {"step": 46, "date": "2027-01-01",
              "baseline_train_sha256": baseline_hash, "holdout_overlap": audit,
              "mix_sha256": sha256_file(MIX), "context_positions": CONTEXT,
              "plan": "standard", "plan_shares": {k: round(v, 6) for k, v in sorted(shares.items())},
              "corpus": meta, "tokenizers": []}
    for i, path in enumerate(candidates):
        print(f"evaluating {path}", file=sys.stderr)
        entry = evaluate(path, holdout, pairs_train, shares)
        entry["role"] = "frozen v0.1 baseline" if i == 0 else "candidate trained on the standard-plan corpus"
        if i and args.repeat:
            repeat = Path(args.repeat[i - 1])
            entry["repeat_sha256"] = sha256_file(repeat)
            entry["repeat_identical"] = entry["repeat_sha256"] == entry["sha256"]
        record["tokenizers"].append(entry)
    json.dump(record, sys.stdout, indent=1)
    sys.stdout.write("\n")


def main(argv=None):
    """Run one explicit stage. Comparing existing files never trains or exports."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("corpus", help="write the training and held-out corpus")
    p.add_argument("--out", type=Path, default=ROOT / "data/step46/corpus")
    p.add_argument("--data", type=Path, default=ROOT / "data/step45/raw")
    p.add_argument("--splits", type=Path, default=SPLITS, help="Step 29 split folder")
    p.add_argument("--prompts", type=Path, default=ROOT / "benchmarks/configs/step44.json")
    p.set_defaults(func=cmd_corpus)
    p = sub.add_parser("train", help="train one candidate")
    p.add_argument("--corpus", type=Path, default=ROOT / "data/step46/corpus")
    p.add_argument("--vocab", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_train)
    p = sub.add_parser("compare", help="compare v0.1 and candidates")
    p.add_argument("--corpus", type=Path, default=ROOT / "data/step46/corpus")
    p.add_argument("--splits", type=Path, default=SPLITS, help="Step 29 split folder")
    p.add_argument("candidates", nargs="+")
    p.add_argument("--repeat", nargs="*", default=[])
    p.set_defaults(func=cmd_compare)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
