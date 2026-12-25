"""Prepare deterministic SimpleStories splits for the first Mantı checkpoint.

Step 29 (issue #43). Inputs: the eight pinned SimpleStories parquet files
(default data/simplestories/raw) and the Step 28 fixture of 12 stories.
Outputs: train, validation and evaluation JSONL files (default
data/simplestories/splits) plus a small JSON record for benchmarks/results/.
Side effects: writes only those output paths. Raw and split text stay in
ignored directories and must never be committed.

Usage, from the repository root with the pinned data environment:

    .venv/bin/python -I training/data/simplestories.py \
        --record benchmarks/results/2026-12-25_step29_simplestories.json

The decision logic uses only the standard library so the host test suite
can exercise it without pyarrow. Only reading parquet needs pyarrow.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# Pinned source. Sizes and SHA-256 values are the Git LFS pointers that the
# Hugging Face API lists for this revision. A mismatch means the download is
# not the data documented in ADR 0004, so processing stops.
# ---------------------------------------------------------------------------
REPOSITORY = "SimpleStories/SimpleStories"
REVISION = "e63b8adc3b1a1bdc7cac5b500d150b71346b0628"
EVALUATION_FILE = "test-00000-of-00001.parquet"
TRAIN_FILES = tuple(f"train-{i:05d}-of-00007.parquet" for i in range(7))
EXPECTED = {
    EVALUATION_FILE: (16838557, "24a513732fd6c1158e33a6130e3977749ae13d583948e5a2198ed53235e29bec"),
    TRAIN_FILES[0]: (238015938, "ca33531b99f3bebb4125e82f56017c223a4900331b55bcf7cde1b0f750d88fd4"),
    TRAIN_FILES[1]: (238000197, "eac50d3053e1b68345061edbe5aebd90062b5ff4a77d7002ca4c5580360c7664"),
    TRAIN_FILES[2]: (237741821, "71ada93c7f128743c4a94de81f55cc48319bde0636aeb35889aded5d52841427"),
    TRAIN_FILES[3]: (237658974, "cb299fafbef9cb030eebdac229494b313757db746f238084b23131e39b77d71e"),
    TRAIN_FILES[4]: (238085905, "6370179dae77b578e69f0e0882171b6e1586e84fe8e74ce71d8ab3e4246f96e1"),
    TRAIN_FILES[5]: (237848790, "2ca55fb42b239ce8e649f297b11895bc6611af8e5017eb7c46e0ccc05e2a8220"),
    TRAIN_FILES[6]: (237678067, "fe8aa328bfbcbf05f6953c6e9086635a840fe703bf36709a3a4d17806de89998"),
}

# ---------------------------------------------------------------------------
# Split parameters. Changing any of these changes the splits, so bump SALT's
# version suffix and write a new dated record rather than editing an old one.
# ---------------------------------------------------------------------------
SALT = b"manti-step29-validation-v1"
VALIDATION_PERCENT = 1
NGRAM = 13
NEAR_THRESHOLD = 0.5

_WORD = re.compile(r"[a-z0-9]+")
_BLANK_RUN = re.compile(r"\n{3,}")


# ---------------------------------------------------------------------------
# Text normalization and keys
# ---------------------------------------------------------------------------
def normalize(text):
    """Return the canonical form of one story, or "" if nothing remains.

    NFC composes accents so equal-looking text has equal bytes. Line endings
    become LF, trailing spaces are removed from each line, the story is
    trimmed, and runs of blank lines shrink to one blank line, which keeps
    paragraph breaks. Words and punctuation are never changed.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n")).strip()
    return _BLANK_RUN.sub("\n\n", text)


def words(text):
    """Lowercase ASCII letter and digit runs. Punctuation and spacing are ignored.

    SimpleStories is ASCII-only by design, so dropping other characters loses
    nothing there. On other corpora non-ASCII letters would split words.
    """
    return _WORD.findall(text.lower())


def loose_key(text):
    """16-byte digest that is equal for stories differing only in case,
    punctuation or whitespace. Used for duplicate removal and split choice."""
    return hashlib.blake2b(" ".join(words(text)).encode("ascii"), digest_size=16).digest()


def is_validation(key, percent=VALIDATION_PERCENT, salt=SALT):
    """Choose validation membership from the story's own content.

    The choice depends only on the key and salt, never on file order, so a
    rerun or a reordered source gives the same validation set. Stories with
    equal loose keys always land in the same split.
    """
    if not 0 < percent < 100:
        raise ValueError("validation percent must be between 0 and 100")
    digest = hashlib.sha256(salt + b"\0" + key).digest()
    return int.from_bytes(digest[:8], "big") % 100 < percent


def ngrams(tokens, n=NGRAM):
    """Set of 8-byte digests of every run of n consecutive words.

    Thirteen words is long enough that common phrases rarely match by chance,
    following the contamination checks in large language model reports.
    Stories shorter than n words have no n-grams and cannot be flagged.
    A 64-bit digest makes an accidental collision negligible at this scale.
    """
    return {
        hashlib.blake2b(" ".join(tokens[i:i + n]).encode("ascii"), digest_size=8).digest()
        for i in range(len(tokens) - n + 1)
    }


def overlap(grams, *held):
    """Fraction of a story's n-grams found in any held-out set (0 if none)."""
    if not grams:
        return 0.0
    return sum(1 for g in grams if any(g in h for h in held)) / len(grams)


# ---------------------------------------------------------------------------
# Split decisions
# ---------------------------------------------------------------------------
class Splitter:
    """Apply the Step 29 rules to rows of (id, text) in three ordered passes.

    1. evaluation(rows): the publisher's test split, deduplicated. It is
       processed first so that a duplicate is removed from training, never
       from evaluation.
    2. validation_pass(rows): every training row. Removes duplicates, picks
       about VALIDATION_PERCENT of stories for validation and drops any
       validation story that is near an evaluation story.
    3. train_pass(rows): the same training rows again, in the same order.
       Drops stories near evaluation or validation, keeps the rest.

    The two training passes let the full validation set be known before any
    training story is checked, without holding two million stories in RAM.
    Each pass is a generator of kept (id, text) rows, so it must be consumed.
    """

    def __init__(self, fixture=(), n=NGRAM, threshold=NEAR_THRESHOLD,
                 percent=VALIDATION_PERCENT, salt=SALT):
        if not 0 < threshold <= 1:
            raise ValueError("near-duplicate threshold must be in (0, 1]")
        self.n, self.threshold, self.percent, self.salt = n, threshold, percent, salt
        # Start every reported count at zero so the record distinguishes
        # "measured zero" from "not measured".
        self.stats = Counter({f"{split}_{what}": 0 for split, whats in (
            ("evaluation", ("rows", "empty", "non_ascii", "duplicates", "kept")),
            ("train_source", ("rows", "empty", "non_ascii", "duplicates")),
            ("validation", ("too_short_to_check", "sharing_fixture_ngram", "sharing_any_ngram",
                            "near_duplicates", "kept")),
            ("train", ("too_short_to_check", "sharing_fixture_ngram", "sharing_any_ngram",
                       "near_duplicates", "kept"))) for what in whats})
        self.max_overlap = {"validation": 0.0, "train": 0.0}
        self._seen = set()        # loose keys already kept or dropped
        self._eval_grams = set()  # evaluation n-grams
        self._val_grams = set()   # kept validation n-grams
        self._fix_grams = set()   # fixture n-grams, held out but never written
        for text in fixture:
            self._fix_grams |= ngrams(words(normalize(text)), n)
        self._plan = bytearray()  # per training row: 0 dropped, 1 validation, 2 train candidate
        self._phase = "evaluation"

    def _admit(self, split, text):
        """Normalize, drop empty and duplicate stories. Returns (text, key) or None."""
        self.stats[f"{split}_rows"] += 1
        text = normalize(text)
        if not text:
            self.stats[f"{split}_empty"] += 1
            return None
        if not text.isascii():
            self.stats[f"{split}_non_ascii"] += 1
        key = loose_key(text)
        if key in self._seen:
            self.stats[f"{split}_duplicates"] += 1
            return None
        self._seen.add(key)
        return text, key

    def _near(self, split, text, *held):
        """Record overlap statistics and report whether the story is too close."""
        grams = ngrams(words(text), self.n)
        if not grams:
            self.stats[f"{split}_too_short_to_check"] += 1
        if grams & self._fix_grams:
            self.stats[f"{split}_sharing_fixture_ngram"] += 1
        frac = overlap(grams, *held)
        if frac > 0:
            self.stats[f"{split}_sharing_any_ngram"] += 1
        self.max_overlap[split] = max(self.max_overlap[split], frac)
        if frac >= self.threshold:
            self.stats[f"{split}_near_duplicates"] += 1
            return True, grams
        return False, grams

    def evaluation(self, rows):
        """Yield deduplicated evaluation rows and remember their n-grams."""
        if self._phase != "evaluation":
            raise RuntimeError("evaluation must run first and only once")
        self._phase = "validation"
        for row_id, text in rows:
            admitted = self._admit("evaluation", text)
            if admitted:
                self._eval_grams |= ngrams(words(admitted[0]), self.n)
                self.stats["evaluation_kept"] += 1
                yield row_id, admitted[0]

    def validation_pass(self, rows):
        """Yield kept validation rows and plan the fate of every training row."""
        if self._phase != "validation":
            raise RuntimeError("validation_pass must follow evaluation")
        self._phase = "train"
        for row_id, text in rows:
            admitted = self._admit("train_source", text)
            if not admitted:
                self._plan.append(0)
                continue
            text, key = admitted
            if not is_validation(key, self.percent, self.salt):
                self._plan.append(2)
                continue
            near, grams = self._near("validation", text, self._eval_grams, self._fix_grams)
            if near:
                self._plan.append(0)
                continue
            self._val_grams |= grams
            self._plan.append(1)
            self.stats["validation_kept"] += 1
            yield row_id, text

    def train_pass(self, rows):
        """Yield kept training rows. Rows must match validation_pass exactly."""
        if self._phase != "train":
            raise RuntimeError("train_pass must follow validation_pass")
        self._phase = "done"
        index = -1
        for index, (row_id, text) in enumerate(rows):
            if index >= len(self._plan):
                raise ValueError("train_pass received more rows than validation_pass")
            if self._plan[index] != 2:
                continue
            text = normalize(text)
            near, _ = self._near("train", text, self._eval_grams, self._val_grams,
                                 self._fix_grams)
            if near:
                continue
            self.stats["train_kept"] += 1
            yield row_id, text
        if index + 1 != len(self._plan):
            raise ValueError("train_pass received fewer rows than validation_pass")


# ---------------------------------------------------------------------------
# File input and output
# ---------------------------------------------------------------------------
def sha256_file(path, chunk=1 << 20):
    """SHA-256 hex digest of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def verify_inputs(raw, expected=EXPECTED):
    """Check size, then SHA-256, of every pinned file. Raise on any mismatch.

    The cheap size check runs first so a truncated download fails fast.
    """
    for name, (size, digest) in expected.items():
        path = Path(raw) / name
        if not path.is_file():
            raise FileNotFoundError(f"missing input {path}")
        if path.stat().st_size != size:
            raise ValueError(f"{path}: {path.stat().st_size} bytes, expected {size}")
        if sha256_file(path) != digest:
            raise ValueError(f"{path}: SHA-256 differs from revision {REVISION}")


def parquet_rows(raw, name, prefix):
    """Yield (id, story) from one parquet file in stored row order.

    Only the `story` column is read. The id is prefix:row, zero-based, so any
    output line can be traced back to its source row. Needs pyarrow.
    """
    import pyarrow.parquet as pq  # imported here so tests need no pyarrow
    row = 0
    for batch in pq.ParquetFile(Path(raw) / name).iter_batches(columns=["story"], batch_size=8192):
        for story in batch.column(0).to_pylist():
            if story is None:
                raise ValueError(f"{name} row {row}: null story")
            yield f"{prefix}:{row}", story
            row += 1


def training_rows(raw):
    """All training rows across the seven files, in fixed file then row order."""
    for i, name in enumerate(TRAIN_FILES):
        yield from parquet_rows(raw, name, f"train-{i}")


def write_jsonl(path, rows):
    """Write {"id", "text"} lines with LF endings. Returns rows and text bytes.

    JSON lines keep paragraph breaks inside a story without a separator that
    could also occur in the text.
    """
    count = text_bytes = 0
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row_id, text in rows:
            handle.write(json.dumps({"id": row_id, "text": text}, ensure_ascii=False) + "\n")
            count += 1
            text_bytes += len(text.encode("utf-8"))
    return count, text_bytes


def fixture_stories(path):
    """Non-empty lines of the Step 28 fixture, one story per line."""
    return [line for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def main(argv=None):
    """Verify inputs, write the three splits and the evidence record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", default=ROOT / "data/simplestories/raw", type=Path)
    parser.add_argument("--out", default=ROOT / "data/simplestories/splits", type=Path)
    parser.add_argument("--fixture", default=ROOT / "benchmarks/fixtures/step28.txt", type=Path)
    parser.add_argument("--record", required=True, type=Path,
                        help="where to write the JSON evidence record")
    args = parser.parse_args(argv)

    import pyarrow  # fail before any work if the data environment is missing

    print("verifying inputs", file=sys.stderr)
    verify_inputs(args.raw)
    fixture = fixture_stories(args.fixture)
    splitter = Splitter(fixture)
    args.out.mkdir(parents=True, exist_ok=True)
    outputs = {}
    passes = (
        ("evaluation", lambda: splitter.evaluation(parquet_rows(args.raw, EVALUATION_FILE, "test"))),
        ("validation", lambda: splitter.validation_pass(training_rows(args.raw))),
        ("train", lambda: splitter.train_pass(training_rows(args.raw))),
    )
    for split, run in passes:
        print(f"writing {split}", file=sys.stderr)
        path = args.out / f"{split}.jsonl"
        rows, text_bytes = write_jsonl(path, run())
        outputs[split] = {"file": path.name, "stories": rows, "text_bytes": text_bytes,
                          "file_bytes": path.stat().st_size, "sha256": sha256_file(path)}

    record = {
        "step": 29,
        "issue": 43,
        "source": {"repository": REPOSITORY, "revision": REVISION, "license": "MIT",
                   "generator": "gpt-4o-mini-2024-07-18 (dataset `model` column)",
                   "column_used": "story",
                   "files_sha256": {name: d for name, (_, d) in EXPECTED.items()}},
        "environment": {"python": platform.python_version(), "pyarrow": pyarrow.__version__},
        "method": {"normalization": "NFC, CRLF/CR to LF, trailing spaces removed per line, "
                                    "trimmed, 3+ newlines to 2",
                   "duplicate_key": "BLAKE2b-128 of lowercase [a-z0-9]+ words joined by spaces",
                   "priority": "evaluation first, then train files 0-6 in row order",
                   "validation": f"SHA-256(salt + NUL + key) first 8 bytes mod 100 < "
                                 f"{VALIDATION_PERCENT}, salt {SALT.decode()}",
                   "near_duplicate": f"drop if >= {NEAR_THRESHOLD} of a story's {NGRAM}-word "
                                     "n-grams occur in held-out text",
                   "held_out_for_validation": "evaluation and fixture",
                   "held_out_for_train": "evaluation, validation and fixture",
                   "fixture": str(args.fixture.relative_to(ROOT)) if args.fixture.is_relative_to(ROOT)
                              else str(args.fixture),
                   "fixture_stories": len(fixture)},
        "counts": dict(sorted(splitter.stats.items())),
        "max_ngram_overlap": splitter.max_overlap,
        "outputs": outputs,
    }
    args.record.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
