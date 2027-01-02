"""Verify the Step 48 tokenizer against Hugging Face and print JSON without writes."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.tokenizer import bpe, train

RESULTS = ROOT / "benchmarks/results"
FROZEN = ROOT / "training/tokenizer/manti-v0.2/tokenizer.json"
CONFIG = FROZEN.with_name("tokenizer_config.json")


def examples(ref):
    """Reuse the Step 30 inputs and exercise the longest piece and both context budgets."""
    for name, text in train.PARITY_TEXT:
        if text is None:
            text = train.FIXTURE_STORIES.read_text(encoding="utf-8")
        yield name, text.encode()
    yield from train.PARITY_BYTES
    yield "literal specials", b"  <|bos|>hello<|eos|>  "
    yield "longest piece", max((ref.token_bytes(i) for i in range(2, len(ref))), key=len)
    # Each space plus 'a' occupies one token. Training reserves two positions,
    # generation reserves one for BOS before budgeting any generated tokens.
    for count in range(253, 257):
        yield f"context {count}", b" a" * count


def check_case(ref, hf, name, raw):
    """Require exact ID and byte parity on two passes, including literal specials."""
    ids = ref.encode(raw)
    if ref.special_ids.intersection(ids):
        raise ValueError(f"unexpected special ID in {name}")
    if ref.encode(raw, bos=True, eos=True) != [0, *ids, 1]:
        raise ValueError(f"framing changed in {name}")
    try:
        text = raw.decode()
    except UnicodeDecodeError:
        # Only the byte reference accepts arbitrary binary input.
        text = None
    for _ in range(2):
        if ref.encode(raw) != ids or ref.decode(ids) != raw:
            raise ValueError(f"reference mismatch in {name}")
        if text is not None:
            actual = hf.encode(text, add_special_tokens=False).ids
            if actual != ids or hf.decode(actual, skip_special_tokens=False) != text:
                raise ValueError(f"Hugging Face mismatch in {name}")
    return dict(name=name, utf8=text is not None, ids=ids)


def verify():
    """Check the approved Step 46 hashes and check all cases without training."""
    import tokenizers

    if tokenizers.__version__ != "0.23.3":
        raise ValueError("use training/requirements-tokenizer.txt")
    comparison = json.loads((RESULTS / "2027-01-01_step46_tokenizers.json").read_text())
    entry = next(t for t in comparison["tokenizers"] if t["vocab_size"] == 8192)
    digest = train.sha256_file(FROZEN)
    if digest != entry["sha256"] or digest != entry["repeat_sha256"]:
        raise ValueError("expected the repeatable Step 46 Mix 8,192 candidate")

    # Treat typed control-token names as ordinary text in both implementations.
    ref = bpe.Tokenizer.from_file(FROZEN)
    hf = tokenizers.Tokenizer.from_file(str(FROZEN))
    hf.encode_special_tokens = True
    if len(ref) != entry["vocab_size"] or hf.get_vocab() != ref.vocab:
        raise ValueError("vocabulary mismatch")
    cases = [check_case(ref, hf, name, raw) for name, raw in examples(ref)]
    return dict(step=48, version="manti-v0.2", tokenizer_sha256=digest,
                config_sha256=train.sha256_file(CONFIG), tokenizers=tokenizers.__version__,
                vocab_size=len(ref), bos=ref.bos_id, eos=ref.eos_id, cases=cases)


if __name__ == "__main__":
    print(json.dumps(verify(), indent=1))
