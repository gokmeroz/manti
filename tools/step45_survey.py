"""Measure candidate training sources for general-purpose Mantı (Step 45).

Step 45 reviews licensed general text, question answering, reading
comprehension and instruction data before any new training is approved.
This tool collects the measurable part of that review:

* downloads the small candidate files at pinned Hugging Face revisions and
  refuses any file whose size or SHA-256 differs from the pin;
* reads only the first parquet row group of very large sources over HTTP
  range requests, never the whole shard;
* tokenizes every example with the frozen Step 30 tokenizer and reports
  bytes, tokens, the share that fits Mantı's 256-position context and
  non-ASCII examples;
* counts documents that copy or nearly copy the public Step 44 prompts,
  using training/data/decontaminate.py;
* counts questions repeated between official training and held-out splits.

Inputs: network access to huggingface.co (public, unauthenticated), the
frozen tokenizer, the Step 44 prompt file and, optionally, the local Step 29
SimpleStories training split. Outputs: a JSON record on stdout. Side
effects: downloads about 315 MB into --data (default data/step45/raw), which
Git ignores. Nothing is uploaded and no account is used.

Usage, from the repository root with the data environment from Step 29/30:

    .venv/bin/python -I tools/step45_survey.py \\
        --prompts benchmarks/configs/step44.json \\
        --simplestories data/simplestories/splits/train.jsonl \\
        > benchmarks/results/2026-12-30_step45_sources.json

The record holds no timings or dates from the run, so two runs on the same
pinned inputs must produce byte-identical JSON.
"""

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import statistics
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.data.decontaminate import NEAR_THRESHOLD, PROMPT_NGRAM, PromptIndex, words  # noqa: E402

TOKENIZER = ROOT / "training/tokenizer/manti-v0.1/tokenizer.json"
TOKENIZER_SHA256 = "2474d1bd73f90984801b74c652c946339acdecbda26b3b3afb94c0669655b956"
CONTEXT = 256          # Mantı v0.1 positions, including BOS and EOS
SAMPLE_ROW_GROUP = 0   # the only row group read from range-sampled files
HUB = "https://huggingface.co/datasets"

# ---------------------------------------------------------------------------
# Pinned sources. Each file is (path, bytes, Git LFS SHA-256) as listed by
# the public Hugging Face API at the pinned revision on 2026-12-30.
# "full" files are downloaded and verified. "sample" files are read by range
# and only their first row group is measured. "shards" counts the
# equal-sized shards in that subset so the total can be estimated.
# ---------------------------------------------------------------------------
SOURCES = [
    {"key": "wikipedia_simple", "repo": "wikimedia/wikipedia",
     "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa", "mode": "full",
     "files": [("20231101.simple/train-00000-of-00001.parquet", 156885218,
                "31bded16768a47c286becd292079122f5d7d4397a17b87d4250a00ccd581e6f0")]},
    {"key": "cosmopedia_khanacademy", "repo": "HuggingFaceTB/cosmopedia",
     "revision": "0ae6ec63f91742bd2d1eaef4f02232c55d719385", "mode": "full",
     "files": [("data/khanacademy/train-00000-of-00001.parquet", 49139761,
                "193141996fe9609c8fd98e984991c554007c4167014f4c99b7e4e1f10013152c")]},
    {"key": "cosmopedia_stories", "repo": "HuggingFaceTB/cosmopedia",
     "revision": "0ae6ec63f91742bd2d1eaef4f02232c55d719385", "mode": "sample", "shards": 43,
     "files": [("data/stories/train-00000-of-00043.parquet", 276785609,
                "c0c658bbe65657c4e03f4dd593e224ecf763c0a64a6dbe468b3cc3deacfc7a3c")]},
    {"key": "cosmopedia_wikihow", "repo": "HuggingFaceTB/cosmopedia",
     "revision": "0ae6ec63f91742bd2d1eaef4f02232c55d719385", "mode": "sample", "shards": 2,
     "files": [("data/wikihow/train-00000-of-00002.parquet", 250990566,
                "409f601f1c8eb559ca1173816eb48f2b6f6a6ab3e562a7111e78a6229ca7e152")]},
    {"key": "cosmopedia_v2", "repo": "HuggingFaceTB/smollm-corpus",
     "revision": "3ba9d605774198c5868892d7a8deda78031a781f", "mode": "sample", "shards": 104,
     "files": [("cosmopedia-v2/train-00000-of-00104.parquet", 1174424341,
                "5a25721146377d6e7f288c244e991df93e672b8cc3e535fd4aac5da4cdb1491d")]},
    {"key": "fineweb_edu_10bt", "repo": "HuggingFaceFW/fineweb-edu",
     "revision": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", "mode": "sample", "shards": 14,
     "files": [("sample/10BT/000_00000.parquet", 2152819114,
                "b1ba7b2ce4cb5ea6ef42dca40263eabb85f37700d01693a68e9b30a31d78e871")]},
    {"key": "squad", "repo": "rajpurkar/squad",
     "revision": "7b6d24c440a36b6815f21b70d25016731768db1f", "mode": "full",
     "files": [("plain_text/train-00000-of-00001.parquet", 14458314,
                "ea7f52bac024f6b1bdc7aaa2a4ee302cba8c2fdc8d4a235cf18a9a5196b6175b"),
               ("plain_text/validation-00000-of-00001.parquet", 1819889,
                "8c6646d36bd5a95061e076788cf3161d11f6f3e7d625dac7a83bbed0a49f69f7")]},
    {"key": "nq_open", "repo": "google-research-datasets/nq_open",
     "revision": "5dd9790a83002ad084ddeb7c420dc716852c6f28", "mode": "full",
     "files": [("nq_open/train-00000-of-00001.parquet", 4464642,
                "25d3a544324f900b31ebc05a3a5686bdd5b9b42738133500675c3f20eee7d83a"),
               ("nq_open/validation-00000-of-00001.parquet", 213603,
                "b074bed0bccb56fa1551a8ac1c9c51ce89bc11c7fbb6a9c713b2c33a98531e12")]},
    {"key": "boolq", "repo": "google/boolq",
     "revision": "35b264d03638db9f4ce671b711558bf7ff0f80d5", "mode": "full",
     "files": [("data/train-00000-of-00001.parquet", 3685146,
                "4f028e992c0bd4df30b9f056f4946b64f5c23028034ff0ed5ea467d8538cc623"),
               ("data/validation-00000-of-00001.parquet", 1257630,
                "52355d11524b4b874a9b9dcc278feb10f672d52c4f4eff9872e695ede59820f8")]},
    {"key": "arc", "repo": "allenai/ai2_arc",
     "revision": "210d026faf9955653af8916fad021475a3f00453", "mode": "full",
     "files": [("ARC-Easy/train-00000-of-00001.parquet", 330598,
                "b315db8a4be597dc7daa50a4e70d48dd7c990c32085629e6ccd8c926beaa80b5"),
               ("ARC-Easy/test-00000-of-00001.parquet", 346257,
                "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177"),
               ("ARC-Challenge/train-00000-of-00001.parquet", 189909,
                "e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb"),
               ("ARC-Challenge/test-00000-of-00001.parquet", 203808,
                "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9")]},
    {"key": "dolly", "repo": "databricks/databricks-dolly-15k",
     "revision": "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a", "mode": "full",
     "files": [("databricks-dolly-15k.jsonl", 13085339,
                "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec")]},
    {"key": "oasst2", "repo": "OpenAssistant/oasst2",
     "revision": "179dd21fc55192153d94adb0e0ce8f69e222bf75", "mode": "full",
     "files": [("data/train-00000-of-00001-88ba0162028a73fc.parquet", 63494018,
                "9638227b41b0a4fb69afa5d5c4b52e3fb6abfd56c9870d81bae32c9981e769b1"),
               ("data/validation-00000-of-00001-1deeef95c3248fe0.parquet", 3180111,
                "fd46c63babc0756909a957ee40975bcf5610d58c5d1ab5ff2c57c0f57be1f273")]},
]


# ---------------------------------------------------------------------------
# File access
# ---------------------------------------------------------------------------
def file_url(source, path):
    """Download URL pinned to the source revision, never to a moving branch."""
    return f"{HUB}/{source['repo']}/resolve/{source['revision']}/{path}"


def sha256_file(path, chunk=1 << 20):
    """SHA-256 hex digest of a local file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def fetch(source, path, size, sha256, data_dir):
    """Return a verified local copy of one pinned file, downloading if needed.

    The download goes to a .part file that is renamed only after its size
    and SHA-256 match the pin, so an interrupted or altered download never
    looks complete. A mismatching existing file stops the run instead of
    being overwritten, because it may be someone's evidence.
    """
    local = Path(data_dir) / source["repo"].replace("/", "__") / path
    if local.exists():
        if local.stat().st_size != size or sha256_file(local) != sha256:
            raise SystemExit(f"{local}: size or SHA-256 differs from the pin; move it aside")
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    part = local.with_name(local.name + ".part")
    with urllib.request.urlopen(file_url(source, path), timeout=120) as response, \
            open(part, "wb") as out:
        while block := response.read(1 << 20):
            out.write(block)
    if part.stat().st_size != size or sha256_file(part) != sha256:
        raise SystemExit(f"{path}: downloaded size or SHA-256 differs from the pin")
    part.rename(local)
    return local


class RangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file using HTTP Range requests.

    pyarrow reads the parquet footer and then only the column chunks it
    needs, so a 2 GB shard costs a few megabytes. The total size comes from
    the Content-Range header and must equal the pinned size; otherwise the
    remote file is not the pinned one and reading stops.
    """

    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0
        self._range(0, 0)

    def _range(self, start, end):
        """Check both endpoints and total before reading any potentially large body."""
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        length = end - start + 1
        with urllib.request.urlopen(request, timeout=120) as response:
            expected = f"bytes {start}-{end}/{self.size}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise OSError(f"{self.url}: expected partial response for {expected}")
            # Bound the read even if the server ignores its advertised range.
            data = response.read(length + 1)
        if len(data) != length:
            raise OSError(f"{self.url}: wrong range length at {start}")
        return data

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        if base + offset < 0:
            raise ValueError("negative seek position")
        self.pos = base + offset
        return self.pos

    def readinto(self, buffer):
        """Advance only after receiving the requested bytes."""
        if not len(buffer) or self.pos >= self.size:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        data = self._range(self.pos, end)
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def parquet_rows(path, columns):
    """Yield dict rows from a local parquet file, reading only columns."""
    import pyarrow.parquet as pq
    table = pq.read_table(path, columns=columns)
    yield from table.to_pylist()


def sample_rows(source, path, size, columns):
    """Return (rows of row group 0, rows in the whole file) read by range."""
    import pyarrow.parquet as pq
    handle = RangeFile(file_url(source, path), size)
    parquet = pq.ParquetFile(handle)
    rows = parquet.read_row_group(SAMPLE_ROW_GROUP, columns=columns).to_pylist()
    return rows, parquet.metadata.num_rows


# ---------------------------------------------------------------------------
# Example builders. Each yields (split, text). The joined text is the
# measured unit; the training format (separators, roles, special tokens) is
# a later decision, so newlines stand in for it here.
# ---------------------------------------------------------------------------
def join(*parts):
    """Join the non-empty stripped parts with single newlines."""
    return "\n".join(p.strip() for p in parts if p and p.strip())


def split_of(path):
    """Name the split a file belongs to from its file name."""
    name = Path(path).name
    for split in ("validation", "test", "train"):
        if name.startswith(split):
            return split
    return "train"


def build_text(rows, split):
    """Generic documents with a single text column."""
    for row in rows:
        yield split, row["text"]


def build_squad(rows, split):
    """Passage, question and the first reference answer."""
    for row in rows:
        yield split, join(row["context"], row["question"], row["answers"]["text"][0])


def build_nq(rows, split):
    """Closed-book question and the first reference answer."""
    for row in rows:
        yield split, join(row["question"], row["answer"][0])


def build_boolq(rows, split):
    """Passage, question and a yes/no answer word."""
    for row in rows:
        yield split, join(row["passage"], row["question"] + "?", "yes" if row["answer"] else "no")


def build_arc(rows, split):
    """Question, lettered choices and the text of the correct choice.

    A row whose answer key names no listed choice raises, because a silently
    skipped row would hide a format change in the source.
    """
    for row in rows:
        labels, texts = row["choices"]["label"], row["choices"]["text"]
        choices = " ".join(f"{label}. {text}" for label, text in zip(labels, texts))
        yield split, join(row["question"], choices, texts[labels.index(row["answerKey"])])


def build_dolly(rows, split):
    """Instruction, optional reference context and the human response."""
    for row in rows:
        yield split, join(row["instruction"], row["context"], row["response"])


def oasst2_pairs(rows):
    """Return English (prompt, best reply) pairs from oasst2 message rows.

    oasst2 stores conversation trees as one row per message. A pair is an
    English assistant message ranked first (rank 0) among its siblings whose
    parent is an English prompter message. Deleted messages and messages
    that failed review are skipped, as are synthetic messages. Later turns
    of a conversation appear as their own pairs without the earlier turns.
    """
    by_id = {row["message_id"]: row for row in rows}

    def usable(row):
        return (row["lang"] == "en" and not row["deleted"] and not row["synthetic"]
                and row["review_result"] is not False)

    for row in rows:
        if row["role"] != "assistant" or row["rank"] != 0 or not usable(row):
            continue
        parent = by_id.get(row["parent_id"])
        if parent and parent["role"] == "prompter" and usable(parent):
            yield parent["text"], row["text"]


def build_oasst2(rows, split):
    """English prompt and best-ranked reply, joined."""
    for prompt, reply in oasst2_pairs(list(rows)):
        yield split, join(prompt, reply)


BUILDERS = {
    "wikipedia_simple": (build_text, ["text"]),
    "cosmopedia_khanacademy": (build_text, ["text", "audience"]),
    "cosmopedia_stories": (build_text, ["text", "audience"]),
    "cosmopedia_wikihow": (build_text, ["text", "audience"]),
    "cosmopedia_v2": (build_text, ["text", "audience"]),
    "fineweb_edu_10bt": (build_text, ["text"]),
    "squad": (build_squad, ["context", "question", "answers"]),
    "nq_open": (build_nq, ["question", "answer"]),
    "boolq": (build_boolq, ["question", "answer", "passage"]),
    "arc": (build_arc, ["question", "choices", "answerKey"]),
    "dolly": (build_dolly, None),
    "oasst2": (build_oasst2, ["message_id", "parent_id", "text", "role", "lang",
                              "review_result", "deleted", "rank", "synthetic"]),
}


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------
class Tally:
    """Accumulate token and overlap statistics for one split of one source.

    Token counts exclude BOS and EOS; framed counts add both, which is how
    Step 30 frames stories. An example "fits" when its framed length is at
    most CONTEXT. fit_framed_tokens sums the framed length of fitting
    examples only: the usable size of a question-answer or instruction
    source if long pairs are dropped rather than cut. Overlap counts documents with any protected-prompt match
    and, per prompt, documents at or above the threshold.
    """

    def __init__(self, tokenizer, index):
        self.tokenizer, self.index = tokenizer, index
        self.examples = self.text_bytes = self.tokens = self.fits = self.non_ascii = 0
        self.fit_tokens = 0
        self.lengths = []
        self.matching = 0
        self.by_prompt, self.contiguous = Counter(), Counter()
        self.digest = hashlib.sha256()

    def add(self, texts):
        """Measure one batch of texts. Empty texts are an input error."""
        encoded = self.tokenizer.encode_batch(texts, add_special_tokens=False)
        for text, encoding in zip(texts, encoded):
            if not text:
                raise ValueError("empty example; the builder produced no text")
            data = text.encode("utf-8")
            # Length-prefix each text so that a different split between texts
            # cannot produce the same digest.
            self.digest.update(len(data).to_bytes(8, "big") + data)
            count = len(encoding.ids)
            self.examples += 1
            self.text_bytes += len(data)
            self.tokens += count
            self.lengths.append(count + 2)
            if count + 2 <= CONTEXT:
                self.fits += 1
                self.fit_tokens += count + 2
            self.non_ascii += not text.isascii()
            hits = self.index.scan(text)
            if hits:
                self.matching += 1
                for prompt_id, (_, contiguous) in hits.items():
                    self.by_prompt[prompt_id] += 1
                    self.contiguous[prompt_id] += contiguous

    def result(self):
        """JSON-ready summary. Ratios are rounded so reruns compare exactly."""
        return {
            "examples": self.examples,
            "text_bytes": self.text_bytes,
            "tokens": self.tokens,
            "framed_tokens": self.tokens + 2 * self.examples,
            "tokens_per_byte": round(self.tokens / self.text_bytes, 5),
            "mean_framed_tokens": round((self.tokens + 2 * self.examples) / self.examples, 2),
            "median_framed_tokens": statistics.median(self.lengths),
            "fit_context": self.fits,
            "fit_context_fraction": round(self.fits / self.examples, 4),
            "fit_framed_tokens": self.fit_tokens,
            "non_ascii_examples": self.non_ascii,
            "text_sha256": self.digest.hexdigest(),
            "prompt_overlap": {
                "documents": self.matching,
                "by_prompt": dict(sorted(self.by_prompt.items())),
                "contiguous_by_prompt": dict(sorted(
                    (k, v) for k, v in self.contiguous.items() if v)),
            },
        }


def measure(texts_by_split, tokenizer, index, batch=1024):
    """Tally (split, text) pairs per split, encoding in batches."""
    tallies, pending = {}, {}
    for split, text in texts_by_split:
        pending.setdefault(split, []).append(text)
        if len(pending[split]) >= batch:
            tallies.setdefault(split, Tally(tokenizer, index)).add(pending.pop(split))
    for split, texts in pending.items():
        tallies.setdefault(split, Tally(tokenizer, index)).add(texts)
    return {split: tallies[split].result() for split in sorted(tallies)}


def repeated_questions(rows_by_split, field):
    """Count held-out questions whose normalized words also occur in training.

    Official splits are not always disjoint at the question level. A
    repeated question lets a model score by memorizing the training answer,
    so the evaluation plan must drop or report these.
    """
    train = {tuple(words(row[field])) for row in rows_by_split.get("train", [])}
    result = {}
    for split, rows in sorted(rows_by_split.items()):
        if split != "train":
            result[split] = sum(tuple(words(row[field])) in train for row in rows)
    return result


def survey_source(source, tokenizer, index, data_dir):
    """Measure one source. Returns its record entry."""
    builder, columns = BUILDERS[source["key"]]
    entry = {"repo": source["repo"], "revision": source["revision"], "mode": source["mode"],
             "files": [{"path": p, "bytes": b, "sha256": s} for p, b, s in source["files"]]}
    rows_by_split, audience = {}, Counter()
    if source["mode"] == "full":
        for path, size, sha in source["files"]:
            local = fetch(source, path, size, sha, data_dir)
            if path.endswith(".jsonl"):
                with open(local, encoding="utf-8") as handle:
                    rows = [json.loads(line) for line in handle if line.strip()]
            else:
                rows = list(parquet_rows(local, columns))
            rows_by_split.setdefault(split_of(path), []).extend(rows)
    else:
        (path, size, _), = source["files"]
        rows, file_rows = sample_rows(source, path, size, columns)
        rows_by_split["train"] = rows
        entry["sample"] = {"row_group": SAMPLE_ROW_GROUP, "rows": len(rows),
                           "first_file_rows": file_rows, "shards": source["shards"],
                           "estimated_rows": file_rows * source["shards"]}
    for rows in rows_by_split.values():
        audience.update(row["audience"] for row in rows if "audience" in row)
    if audience:
        entry["audience"] = dict(sorted(audience.items()))
    pairs = ((split, text) for split, rows in sorted(rows_by_split.items())
             for split, text in builder(rows, split))
    entry["splits"] = measure(pairs, tokenizer, index)
    if source["mode"] == "sample":
        train = entry["splits"]["train"]
        # Estimate = shards x rows in the first shard x sampled mean tokens.
        # Shards in these subsets are near-equal in size, but the sample is
        # one row group, so the figure is a planning estimate, not a count.
        entry["sample"]["estimated_tokens"] = round(
            entry["sample"]["estimated_rows"] * train["tokens"] / train["examples"])
    field = {"squad": "question", "nq_open": "question", "boolq": "question"}.get(source["key"])
    if field:
        entry["repeated_heldout_questions"] = repeated_questions(rows_by_split, field)
    return entry


def survey_simplestories(path, index):
    """Count protected-prompt matches in the local Step 29 training split.

    Tokens for this split are already in the Step 30 record, so only overlap
    is measured here. Returns None when the local split is absent.
    """
    if not path or not Path(path).exists():
        return None
    matching, by_prompt, contiguous, stories = 0, Counter(), Counter(), 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            stories += 1
            hits = index.scan(json.loads(line)["text"])
            if hits:
                matching += 1
                for prompt_id, (_, whole) in hits.items():
                    by_prompt[prompt_id] += 1
                    contiguous[prompt_id] += whole
    return {"file": "data/simplestories/splits/train.jsonl", "sha256": sha256_file(path),
            "stories": stories,
            "prompt_overlap": {"documents": matching, "by_prompt": dict(sorted(by_prompt.items())),
                               "contiguous_by_prompt": dict(sorted(
                                   (k, v) for k, v in contiguous.items() if v))}}


def main(argv=None):
    """Survey the selected sources and emit one reproducible JSON record."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--prompts", type=Path, default=ROOT / "benchmarks/configs/step44.json",
                        help="Step 44 prompt file to protect")
    parser.add_argument("--data", type=Path, default=ROOT / "data/step45/raw",
                        help="download directory (ignored by Git)")
    parser.add_argument("--simplestories", type=Path, default=None,
                        help="optional local Step 29 train.jsonl to scan for prompt copies")
    parser.add_argument("--only", nargs="*", default=None, help="limit to these source keys")
    args = parser.parse_args(argv)

    if args.only is not None and (not args.only or set(args.only) - {s["key"] for s in SOURCES}):
        parser.error("--only requires known source keys")
    if args.simplestories is not None and not args.simplestories.is_file():
        parser.error("missing SimpleStories training split")
    from tokenizers import Tokenizer
    if sha256_file(TOKENIZER) != TOKENIZER_SHA256:
        raise SystemExit("frozen tokenizer SHA-256 differs from Step 30")
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    config = json.loads(args.prompts.read_text(encoding="utf-8"))
    index = PromptIndex((case["id"], case["prompt"]) for case in config["cases"])

    record = {
        "step": 45,
        "date": "2026-12-30",
        "tokenizer": {"path": str(TOKENIZER.relative_to(ROOT)), "sha256": TOKENIZER_SHA256},
        "context_positions": CONTEXT,
        "protected_prompts": {"file": "benchmarks/configs/step44.json",
                              "sha256": sha256_file(args.prompts), "cases": len(index.prompts),
                              "window_words": PROMPT_NGRAM, "threshold": NEAR_THRESHOLD},
        "sources": {},
    }
    for source in SOURCES:
        if args.only is None or source["key"] in args.only:
            print(f"measuring {source['key']}", file=sys.stderr)
            record["sources"][source["key"]] = survey_source(source, tokenizer, index, args.data)
    if args.only is None:
        print("scanning SimpleStories", file=sys.stderr)
        record["simplestories_train"] = survey_simplestories(args.simplestories, index)
    json.dump(record, sys.stdout, indent=1, ensure_ascii=False, sort_keys=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
