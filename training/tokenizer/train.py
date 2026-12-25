"""Train, compare and freeze the Mantı byte-level BPE tokenizer.

Step 30 (issue #44). Needs the pinned `tokenizers` package from
training/requirements-tokenizer.txt and the Step 29 splits in
data/simplestories/splits/. Every command checks the size and SHA-256 of
each split it reads against the Step 29 record before using it.

Commands, run from the repository root:

    # Train one candidate on the training split only (about 4-6 minutes).
    .venv/bin/python -I training/tokenizer/train.py train --vocab 4096 \
        --out data/tokenizer/bpe4096/tokenizer.json

    # Measure candidates on the validation split and the Step 28 fixture.
    .venv/bin/python -I training/tokenizer/train.py compare \
        data/tokenizer/bpe4096/tokenizer.json data/tokenizer/bpe8192/tokenizer.json \
        --out data/tokenizer/comparison.json

    # Copy the chosen candidate into Git, count tokens in every split,
    # write parity fixtures and the record.
    .venv/bin/python -I training/tokenizer/train.py freeze \
        data/tokenizer/bpe4096/tokenizer.json --repeat data/tokenizer/bpe4096-repeat/tokenizer.json \
        --comparison data/tokenizer/comparison.json \
        --record benchmarks/results/2026-12-25_step30_tokenizer.json

Side effects: `train` and `compare` write only under the given --out paths.
`freeze` writes training/tokenizer/manti-v0.1/tokenizer.json,
tests/fixtures/tokenizer_parity.json and the record. No story text from the
splits is written to a tracked file.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpe  # noqa: E402  (standard-library reference, same directory)

SPLITS = ROOT / "data" / "simplestories" / "splits"
STEP29_RECORD = ROOT / "benchmarks" / "results" / "2026-12-25_step29_simplestories.json"
FIXTURE_STORIES = ROOT / "benchmarks" / "fixtures" / "step28.txt"
FROZEN = ROOT / "training" / "tokenizer" / "manti-v0.1" / "tokenizer.json"
PARITY = ROOT / "tests" / "fixtures" / "tokenizer_parity.json"

# Small prototype from AGENTS.md section 6.2, used only to show how much of
# the parameter budget the embedding table takes at each vocabulary size.
PROTOTYPE = {"d": 384, "layers": 8, "q_heads": 6, "kv_heads": 2, "ffn": 1280}

# Context lengths worth reporting for the PSP (AGENTS.md section 6.2).
CONTEXTS = (128, 256, 512)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def load_tokenizers():
    """Import the Hugging Face package, or stop with an install hint."""
    try:
        import tokenizers
    except ImportError:
        sys.exit("tokenizers is missing: .venv/bin/pip install -r training/requirements-tokenizer.txt")
    return tokenizers


def sha256_file(path):
    """SHA-256 hex digest of a file, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_split(name):
    """Return the Step 29 entry for one split after checking its file.

    Stops if the size or SHA-256 differs, because then the tokenizer would be
    trained or measured on data other than the recorded splits.
    """
    entry = json.loads(STEP29_RECORD.read_text())["outputs"][name]
    path = SPLITS / entry["file"]
    if not path.is_file():
        sys.exit(f"{path} is missing. Run training/data/simplestories.py first (docs/step29.md).")
    if path.stat().st_size != entry["file_bytes"] or sha256_file(path) != entry["sha256"]:
        sys.exit(f"{path} does not match the Step 29 record. Rebuild the splits.")
    return dict(entry, path=path)


def stories(path):
    """Yield the text of each story in a Step 29 JSONL file, in file order."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)["text"]


def batches(iterable, size=2000):
    """Group an iterable into lists of up to `size` items."""
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def new_tokenizer(tk):
    """An untrained Tokenizer with the Mantı pre-tokenizer and decoder.

    Split applies bpe.PATTERN to the text. ByteLevel with use_regex=False
    then only maps bytes to GPT-2's printable characters, so the split rule
    stays the ASCII-only one. No normalizer and no post-processor: callers
    add BOS and EOS by ID, as the reference and the C encoder do.
    """
    tok = tk.Tokenizer(tk.models.BPE())
    tok.pre_tokenizer = tk.pre_tokenizers.Sequence([
        tk.pre_tokenizers.Split(tk.Regex(bpe.PATTERN), behavior="isolated", invert=False),
        tk.pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = tk.decoders.ByteLevel()
    return tok


def cmd_train(args):
    """Train one candidate on the training split and save its tokenizer.json."""
    tk = load_tokenizers()
    split = verify_split("train")
    tok = new_tokenizer(tk)
    # The 256-character byte alphabet guarantees a token for every byte,
    # including bytes the ASCII-only corpus never contains (byte fallback).
    trainer = tk.trainers.BpeTrainer(
        vocab_size=args.vocab,
        min_frequency=0,
        special_tokens=list(bpe.SPECIAL_TOKENS),
        initial_alphabet=tk.pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    start = time.monotonic()
    tok.train_from_iterator(stories(split["path"]), trainer, length=split["stories"])
    seconds = time.monotonic() - start
    if tok.get_vocab_size() != args.vocab:
        sys.exit(f"trained {tok.get_vocab_size()} tokens, expected {args.vocab}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out))
    bpe.Tokenizer.from_file(out)  # the reference must accept what we wrote
    print(json.dumps({"vocab": args.vocab, "seconds": round(seconds, 1),
                      "sha256": sha256_file(out), "path": str(out)}, indent=2))


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------
def parameter_budget(vocab):
    """Parameters of the AGENTS.md prototype at a vocabulary size.

    P = V*d + L*(2*d*d + 2*d*k*d_h + 3*d*f + 2*d) + d, with tied embeddings.
    """
    p = PROTOTYPE
    d, head = p["d"], p["d"] // p["q_heads"]
    per_layer = 2 * d * d + 2 * d * p["kv_heads"] * head + 3 * d * p["ffn"] + 2 * d
    total = vocab * d + p["layers"] * per_layer + d
    return {"embedding": vocab * d, "total": total, "embedding_share": round(vocab * d / total, 4)}


def percentile(sorted_values, q):
    """Nearest-rank percentile of an already sorted list."""
    index = math.ceil(q / 100 * len(sorted_values)) - 1
    return sorted_values[max(0, index)]


def measure(path, tk, validation):
    """Measure one candidate on the validation split and the Step 28 fixture.

    Hugging Face encodes every story, and the reference encodes it again:
    any story whose IDs differ is counted as a mismatch. Word coverage comes
    from the reference's merges of each distinct pre-token.
    """
    hf = tk.Tokenizer.from_file(str(path))
    hf.encode_special_tokens = True
    ref = bpe.Tokenizer.from_file(path)
    vocab = hf.get_vocab_size()

    lengths, used, mismatches = [], Counter(), 0
    pieces = Counter()
    total_tokens = total_bytes = 0
    for batch in batches(stories(validation["path"])):
        for text, enc in zip(batch, hf.encode_batch(batch, add_special_tokens=False)):
            ids = enc.ids
            data = text.encode("utf-8")
            if ids != ref.encode(data):
                mismatches += 1
            pieces.update(bpe.pretokenize(data))
            lengths.append(len(ids) + 2)  # framed as BOS + story + EOS
            used.update(ids)
            total_tokens += len(ids)
            total_bytes += len(data)
    # Single-byte tokens are mostly punctuation and newlines, which no merge
    # can shorten. Single letters show words that BPE had to spell out.
    single_byte = sum(n for i, n in used.items() if len(ref.token_bytes(i)) == 1)
    single_letter = sum(n for i, n in used.items() if len(ref.token_bytes(i)) == 1 and ref.token_bytes(i).isalpha())

    # Word coverage: a "word" is a pre-token of letters with an optional
    # leading space, which is what the second rule of bpe.PATTERN matches.
    words = one_token = word_tokens = 0
    for piece, n in pieces.items():
        if piece.lstrip(b" ").isalpha():  # False for b"", so space runs are skipped
            k = len(ref._bpe(piece))
            words += n
            word_tokens += k * n
            one_token += n if k == 1 else 0

    fixture = FIXTURE_STORIES.read_bytes()
    fixture_ids = ref.encode(fixture)
    lengths.sort()
    token_lengths = [len(ref.token_bytes(i)) for i in range(2, vocab)]
    return {
        "path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        "sha256": sha256_file(path),
        "vocab_size": vocab,
        "merges": vocab - 2 - 256,
        "longest_token_bytes": max(token_lengths),
        "validation": {
            "stories": len(lengths),
            "text_bytes": total_bytes,
            "tokens": total_tokens,
            "tokens_per_byte": round(total_tokens / total_bytes, 5),
            "bytes_per_token": round(total_bytes / total_tokens, 4),
            "framed_story_tokens": {
                "median": statistics.median(lengths),
                "p90": percentile(lengths, 90),
                "p99": percentile(lengths, 99),
                "max": lengths[-1],
                **{f"share_within_{c}": round(sum(n <= c for n in lengths) / len(lengths), 4) for c in CONTEXTS},
            },
            "words": words,
            "words_as_one_token": round(one_token / words, 4),
            "tokens_per_word": round(word_tokens / words, 4),
            "single_byte_token_share": round(single_byte / total_tokens, 5),
            "single_letter_token_share": round(single_letter / total_tokens, 5),
            "vocab_ids_used": len(used),
            "vocab_ids_unused": vocab - len(used),
            "reference_mismatched_stories": mismatches,
        },
        "step28_fixture": {
            "bytes": len(fixture),
            "tokens": len(fixture_ids),
            "tokens_per_byte": round(len(fixture_ids) / len(fixture), 5),
        },
        "prototype_parameters": parameter_budget(vocab),
    }


def cmd_compare(args):
    """Measure each candidate and write the comparison JSON."""
    tk = load_tokenizers()
    validation = verify_split("validation")
    results = [measure(Path(p).resolve(), tk, validation) for p in args.candidates]
    for r in results:
        if r["validation"]["reference_mismatched_stories"]:
            sys.exit(f"reference and tokenizers disagree on {r['path']}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


# ---------------------------------------------------------------------------
# Freezing
# ---------------------------------------------------------------------------
# Edge cases for the parity fixtures. Strings are passed to Hugging Face;
# the bytes cases are invalid UTF-8, which only the reference accepts.
PARITY_TEXT = [
    ("empty", ""),
    ("plain", "Once upon a time"),
    ("one space", " "),
    ("two spaces", "  "),
    ("leading spaces", "  lead"),
    ("trailing spaces", "end  "),
    ("inner double space", "a  b"),
    ("newline", "\n"),
    ("paragraph break", "The end.\n\nThe next day"),
    ("tab", "a\tb"),
    ("crlf", "line one\r\nline two"),
    ("all ascii whitespace", "\t\n\x0b\x0c\r x"),
    ("contractions", "I'm sure they'll say we've done it, don't you think? He'd know. It's fine."),
    ("uppercase contraction", "DON'T STOP"),
    ("quotes", "\"Run!\" she said. 'Now,' he whispered."),
    ("punctuation run", "Wait... what?!"),
    ("hyphen and brackets", "a well-known (old) map"),
    ("digits", "3 cats, 42 dogs, 2026-12-25, 3.14 and 1000000"),
    ("special lookalike bos", "<|bos|>"),
    ("special lookalike eos", "The end.<|eos|>"),
    ("control bytes", "\x00\x01\x1f\x7f"),
    ("latin accents", "café, naïve façade"),
    ("turkish", "Örümcek Adam ve mantı"),
    ("cjk", "日本語"),
    ("emoji", "a 🕷️ b 👨‍👩‍👧"),
    ("non-ascii spaces", "a\u00a0b\u2028c"),
    ("repeat letters", "aaaaaaaa"),
    ("repeat words", "the the the the"),
    ("step28 fixture", None),
]
PARITY_BYTES = [
    ("invalid lone continuation", b"abc\x80def"),
    ("invalid truncated sequence", b"caf\xc3"),
    ("invalid ff fe", b"\xff\xfe"),
    ("every byte value", bytes(range(256))),
]


def parity_cases(hf, ref):
    """Build the parity fixture list and stop if the two encoders differ."""
    cases = []
    for name, text in PARITY_TEXT:
        if text is None:
            text = FIXTURE_STORIES.read_text(encoding="utf-8")
        ids = hf.encode(text, add_special_tokens=False).ids
        if ids != ref.encode(text.encode("utf-8")):
            sys.exit(f"parity case {name!r} differs between tokenizers and the reference")
        if hf.decode(ids, skip_special_tokens=False) != text:
            sys.exit(f"parity case {name!r} does not round-trip through tokenizers")
        cases.append({"name": name, "text": text, "hex": text.encode("utf-8").hex(),
                      "ids": ids, "source": "tokenizers"})
    for name, data in PARITY_BYTES:
        ids = ref.encode(data)
        if ref.decode(ids) != data:
            sys.exit(f"parity case {name!r} does not round-trip through the reference")
        cases.append({"name": name, "text": None, "hex": data.hex(), "ids": ids, "source": "reference"})
    return cases


def count_split(hf, split):
    """Count tokens in one split, with and without BOS and EOS framing.

    Also lists how many of the 256 byte values occur, because byte tokens
    that never occur in training keep untrained embeddings.
    """
    tokens = stories_n = text_bytes = 0
    seen = set()
    for batch in batches(stories(split["path"]), 5000):
        for text, enc in zip(batch, hf.encode_batch(batch, add_special_tokens=False)):
            data = text.encode("utf-8")
            tokens += len(enc.ids)
            text_bytes += len(data)
            seen.update(data)
            stories_n += 1
    if stories_n != split["stories"] or text_bytes != split["text_bytes"]:
        sys.exit(f"{split['file']}: counts differ from the Step 29 record")
    return {"file": split["file"], "sha256": split["sha256"], "stories": stories_n,
            "text_bytes": text_bytes, "tokens": tokens, "framed_tokens": tokens + 2 * stories_n,
            "tokens_per_byte": round(tokens / text_bytes, 5), "distinct_byte_values": len(seen)}


def cmd_freeze(args):
    """Freeze the chosen candidate and write fixtures and the record."""
    tk = load_tokenizers()
    source = Path(args.candidate).resolve()
    digest = sha256_file(source)
    repeat = None
    if args.repeat:
        repeat_digest = sha256_file(args.repeat)
        if repeat_digest != digest:
            sys.exit("the repeat training run differs from the candidate")
        repeat = {"path": args.repeat, "sha256": repeat_digest, "identical": True}

    FROZEN.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, FROZEN)
    hf = tk.Tokenizer.from_file(str(FROZEN))
    hf.encode_special_tokens = True
    ref = bpe.Tokenizer.from_file(FROZEN)

    cases = parity_cases(hf, ref)
    PARITY.write_text(json.dumps({
        "tokenizer": str(FROZEN.relative_to(ROOT)),
        "tokenizer_sha256": digest,
        "note": "IDs exclude BOS and EOS. 'tokenizers' cases were produced by Hugging Face "
                "tokenizers with encode_special_tokens = True and matched the reference; "
                "'reference' cases are invalid UTF-8 that only the byte-level reference accepts.",
        "cases": cases,
    }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    counts = {name: count_split(hf, verify_split(name)) for name in ("train", "validation", "evaluation")}
    comparison = json.loads(Path(args.comparison).read_text()) if args.comparison else None
    spec = json.loads(FROZEN.read_text())
    record = {
        "step": 30,
        "issue": 44,
        "tokenizer": {
            "path": str(FROZEN.relative_to(ROOT)),
            "sha256": digest,
            "bytes": FROZEN.stat().st_size,
            "vocab_size": hf.get_vocab_size(),
            "merges": len(spec["model"]["merges"]),
            "special_tokens": {t: i for i, t in enumerate(bpe.SPECIAL_TOKENS)},
            "byte_tokens": 256,
            "repeat_training": repeat,
        },
        "settings": {
            "model": "BPE, no unk token, no dropout, no byte_fallback flag (the byte alphabet covers every byte)",
            "pre_tokenizer": {"split_pattern": bpe.PATTERN, "byte_level": "add_prefix_space=False, use_regex=False"},
            "normalizer": None,
            "post_processor": None,
            "trainer": {"min_frequency": 0, "initial_alphabet": "ByteLevel.alphabet() (256 bytes)",
                        "special_tokens": list(bpe.SPECIAL_TOKENS)},
            "training_data": "Step 29 train split only",
            "story_framing": "BOS + story + EOS; prompts start with BOS",
        },
        "environment": {
            "python": platform.python_version(),
            "tokenizers": tk.__version__,
            "machine": f"{platform.system()} {platform.machine()}",
        },
        "splits": counts,
        "parity": {"fixture": str(PARITY.relative_to(ROOT)), "cases": len(cases)},
        "comparison": comparison,
    }
    Path(args.record).write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: record[k] for k in ("tokenizer", "splits")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train", help="train one candidate on the training split")
    p.add_argument("--vocab", type=int, required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_train)
    p = sub.add_parser("compare", help="measure candidates on the validation split")
    p.add_argument("candidates", nargs="+")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_compare)
    p = sub.add_parser("freeze", help="freeze a candidate, count tokens, write fixtures and record")
    p.add_argument("candidate")
    p.add_argument("--repeat", help="a second, independently trained copy that must be identical")
    p.add_argument("--comparison", help="JSON written by the compare command")
    p.add_argument("--record", required=True)
    p.set_defaults(func=cmd_freeze)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
