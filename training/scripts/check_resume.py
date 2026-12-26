"""Compare two local latest.pt files and report exact CPU resume parity as JSON."""

import argparse
import json
from pathlib import Path

import torch


def check_values(a, b, key="checkpoint"):
    """Walk metadata separately because assert_close cannot compare strings."""
    if type(a) is not type(b):
        raise AssertionError(f"{key} types differ")
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0, msg=f"{key} differs")
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise AssertionError(f"{key} fields differ")
        for name in a:
            check_values(a[name], b[name], f"{key}.{name}")
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            raise AssertionError(f"{key} lengths differ")
        for i, (left, right) in enumerate(zip(a, b)):
            check_values(left, right, f"{key}[{i}]")
    elif a != b:
        raise AssertionError(f"{key} differs")


def compare(first, second):
    """Require equality of nested tensors, scalar settings, RNG state and losses."""
    a, b = (torch.load(path, map_location="cpu", weights_only=True)
            for path in (first, second))
    check_values(a, b)
    return dict(equal=True, step=a["step"], fields=sorted(a))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.first, args.second)))
