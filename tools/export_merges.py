"""Build the frozen MB01 encoder table locally. Never replace an existing file."""

import struct

from tools.export_manti import FROZEN, OUT, digest
from training.tokenizer.bpe import BYTE_TO_CHAR, Tokenizer

SHA256 = "2474d1bd73f90984801b74c652c946339acdecbda26b3b3afb94c0669655b956"


def merges():
    """Verify the vocabulary layout before using result IDs as merge priorities."""
    if digest(FROZEN.read_bytes()) != SHA256:
        raise ValueError("expected the frozen Mantı v0.1 tokenizer")
    tokenizer = Tokenizer.from_file(FROZEN)
    alphabet = [tokenizer.vocab[BYTE_TO_CHAR[b]] for b in range(256)]
    if sorted(alphabet) != list(range(2, 258)) or len(tokenizer.ranks) != 3838:
        raise ValueError("unexpected byte alphabet or merge count")

    # Sort by numeric pair for binary search. Rank is recoverable from the
    # result ID only because the trainer assigned new IDs in learning order.
    rows = []
    for (left, right), rank in tokenizer.ranks.items():
        a, b, result = (tokenizer.vocab[x] for x in (left, right, left + right))
        if result != rank + 258 or not 2 <= min(a, b) <= max(a, b) < result:
            raise ValueError(f"unexpected merge at rank {rank}")
        rows.append((a, b, result))
    return b"MB01" + struct.pack("<256H", *alphabet) + b"".join(
        struct.pack("<HHH", *row) for row in sorted(rows))


if __name__ == "__main__":
    # A repeat run verifies the local artifact without affecting model exports.
    data = merges()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "manti.merges"
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(data)
    if path.read_bytes() != data:
        raise SystemExit(f"existing file differs: {path}")
    print(path, len(data), digest(data))
