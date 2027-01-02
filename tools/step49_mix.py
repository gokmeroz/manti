"""Recount the standard training mix under the frozen manti-v0.2 tokenizer (Step 49).

Step 45 planned 330,432,000 training targets with the v0.1 tokenizer and
newline-joined pairs. The owner then froze Mix 8,192 as manti-v0.2 (Step 48),
which changes every token count. This tool is planning and accounting only.
It trains nothing, writes no training split and changes no plan. It:

* fixes the pair format as BOS + prompt + "\\n" + answer + EOS and counts,
  per source, fitting examples, framed tokens and the targets that format
  offers under two loss policies (every position, or the answer only);
* rebuilds the Step 46 held-out rows, including the salted Dolly holdout,
  and checks them against the saved Step 46 corpus;
* removes training rows that copy a Step 44 prompt, equal a held-out row, or
  repeat a held-out question, and reports only counts;
* counts the document sources the plan uses;
* compares the unchanged Step 45 plan with what one to three passes over the
  remaining data can supply, and sets out one possible adjustment separately.

Usage, from the repository root with the pinned tokenizer environment:

    .venv/bin/python -I -B tools/step49_mix.py > benchmarks/results/2027-01-02_step49_mix.json

Inputs (all local, verified against their pins before use; nothing is
downloaded): the Step 45 downloads in data/step45/raw, the Step 29
SimpleStories splits, the Step 46 corpus in data/step46/corpus, the frozen
v0.2 tokenizer, the Step 44 prompts and the committed Step 45, 46 and 48
records. Output: one JSON record on stdout with counts and hashes, no source
text and no timings, so repeated runs must be byte-identical. Progress goes
to stderr. A full run reads about 3 GB of text and takes several minutes.
"""

import argparse
from collections import namedtuple
from fractions import Fraction
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import step45_survey as s45  # noqa: E402  (pins, builders and file access)
import step46_tokenizers as s46  # noqa: E402  (holdout salt and shares)
from training.data.decontaminate import NEAR_THRESHOLD, PROMPT_NGRAM, PromptIndex, words  # noqa: E402
from training.tokenizer import bpe  # noqa: E402  (standard-library reference)

RESULTS = ROOT / "benchmarks/results"
TOKENIZER = ROOT / "training/tokenizer/manti-v0.2/tokenizer.json"
STEP30 = RESULTS / "2026-12-25_step30_tokenizer.json"
STEP46 = RESULTS / "2027-01-01_step46_tokenizers.json"
STEP48 = RESULTS / "2027-01-02_step48_tokenizer.json"
MIX = ROOT / "benchmarks/configs/step45_mix.json"
PROMPTS = ROOT / "benchmarks/configs/step44.json"

CONTEXT = 256           # Mantı positions, including BOS and EOS
VOCAB = 8192            # manti-v0.2 (ADR 0012)
SEPARATOR = "\n"        # between prompt and answer; one token (ID 200) in v0.2
PARITY_SAMPLE = 200     # rows per source re-encoded with bpe.py
BATCH = 4096            # texts per Hugging Face encode_batch call
TARGETS_PER_PARAMETER = 20   # the Step 33 budgeting heuristic behind 330,432,000
PAIR_SOURCES = s46.PAIR_SOURCES
DOCUMENT_SOURCES = s46.DOCUMENT_SOURCES
INSTRUCTION_SOURCES = ("dolly", "oasst2")   # written by people as instructions
# The plan needs a tiny fraction of Cosmopedia v2. Only the Step 46 sample of
# shard 0 is local, so its one-pass count is a floor, not the source size.
OPEN_SOURCES = ("cosmopedia_v2",)

# Which fields make up each pair. Prompt parts are joined with newlines in
# this order, exactly as the Step 45 builders join them before the answer.
PAIR_FIELDS = {
    "squad": (("context", "question"), "answers.text[0]"),
    "nq_open": (("question",), "answer[0]"),
    "boolq": (("passage", "question + '?'"), "'yes' or 'no'"),
    "arc": (("question", "lettered choices"), "text of the correct choice"),
    "dolly": (("instruction", "context"), "response"),
    "oasst2": (("English prompter message",), "first-ranked English assistant reply"),
}

Pair = namedtuple("Pair", "source split prompt answer question text")


# ---------------------------------------------------------------------------
# Pair construction
# ---------------------------------------------------------------------------
def pair_parts(key, rows):
    """Yield (prompt parts, answer, question) per example, in Step 45 order.

    question is the field used to detect a held-out question repeated in
    training: the question itself, Dolly's instruction or the OASST2 prompt.
    """
    if key == "squad":
        for r in rows:
            yield (r["context"], r["question"]), r["answers"]["text"][0], r["question"]
    elif key == "nq_open":
        for r in rows:
            yield (r["question"],), r["answer"][0], r["question"]
    elif key == "boolq":
        for r in rows:
            yield (r["passage"], r["question"] + "?"), "yes" if r["answer"] else "no", r["question"]
    elif key == "arc":
        for r in rows:
            labels, texts = r["choices"]["label"], r["choices"]["text"]
            choices = " ".join(f"{label}. {text}" for label, text in zip(labels, texts))
            yield (r["question"], choices), texts[labels.index(r["answerKey"])], r["question"]
    elif key == "dolly":
        for r in rows:
            yield (r["instruction"], r["context"]), r["response"], r["instruction"]
    elif key == "oasst2":
        for prompt, reply in s45.oasst2_pairs(list(rows)):
            yield (prompt,), reply, prompt
    else:
        raise ValueError(f"not a pair source: {key}")


def source_pairs(key, rows, split):
    """Return Pairs whose joined text equals the Step 45 builder's text.

    Running the Step 45 builder alongside guarantees that Step 49 measures
    the same examples Steps 45 and 46 measured. Any difference in count or
    text raises, because it would mean the builders have drifted apart.
    """
    rows = list(rows)
    builder, _ = s45.BUILDERS[key]
    reference = builder(rows, split)
    pairs = []
    for parts, answer, question in pair_parts(key, rows):
        _, text = next(reference)
        if s45.join(*parts, answer) != text:
            raise ValueError(f"{key}: pair text differs from the Step 45 builder")
        pairs.append(Pair(key, split, s45.join(*parts), answer.strip(), question, text))
    if next(reference, None) is not None:
        raise ValueError(f"{key}: Step 45 builder produced extra examples")
    return pairs


def frame(prompt_ids, separator_ids, answer_ids, bos, eos):
    """Return (row IDs, counts) for one pair in the Step 49 format.

    The row is BOS, prompt, separator, answer, EOS. Position i predicts
    row[i + 1], so a row of n IDs offers n - 1 targets when every position
    is trained ("all"). With the prompt masked ("answer"), only the positions
    from the last separator ID onward are trained: they predict each answer
    ID and the final EOS, n_answer + 1 targets.
    """
    ids = [bos, *prompt_ids, *separator_ids, *answer_ids, eos]
    return ids, {"framed_tokens": len(ids), "targets_all": len(ids) - 1,
                 "targets_answer": len(answer_ids) + 1}


def answer_target_positions(row_length, answer_length):
    """Positions whose next-token prediction is trained under the answer-only policy."""
    return list(range(row_length - answer_length - 2, row_length - 1))


# ---------------------------------------------------------------------------
# Protection of evaluation data
# ---------------------------------------------------------------------------
class Protection:
    """Decide whether a training row may be used, counting each removal once.

    Rules apply in order, and a row counts under the first rule it meets:
    1. step44_prompt: it copies a public Step 44 prompt (decontaminate.py);
    2. heldout_text: its normalized words equal those of any held-out row,
       from any source;
    3. heldout_question: a pair whose question equals a held-out question of
       the same source after normalization.
    Only counts are kept, never the matching text.
    """

    RULES = ("step44_prompt", "heldout_text", "heldout_question")

    def __init__(self, index, heldout_texts, heldout_questions):
        self.index = index
        self.texts = {tuple(words(t)) for t in heldout_texts}
        self.questions = {source: {tuple(words(q)) for q in qs}
                          for source, qs in heldout_questions.items()}

    def reason(self, text, source=None, question=None):
        """Return the first rule the row breaks, or None if it may be used."""
        if self.index.scan(text):
            return "step44_prompt"
        if tuple(words(text)) in self.texts:
            return "heldout_text"
        if question is not None and tuple(words(question)) in self.questions.get(source, ()):
            return "heldout_question"
        return None


# ---------------------------------------------------------------------------
# Budget reconciliation
# ---------------------------------------------------------------------------
def largest_remainder(shares, total):
    """Round non-negative Fractions to integers that sum exactly to total.

    Floors first, then gives one extra unit to the largest remainders, ties
    broken by key order, so the result is deterministic.
    """
    floors = {k: int(v) for k, v in shares.items()}
    left = total - sum(floors.values())
    if left < 0 or left > len(shares):
        raise ValueError("shares do not sum to the total")
    for k in sorted(shares, key=lambda k: (-(shares[k] - floors[k]), k))[:left]:
        floors[k] += 1
    return floors


def scale(planned, budget):
    """Scale planned targets to a new total, keeping the plan's proportions."""
    total = sum(planned.values())
    return largest_remainder({k: Fraction(v * budget, total) for k, v in planned.items()}, budget)


def redistribute(planned, caps):
    """Cap each source and move the excess to sources with room.

    caps[k] is None for a source with no binding limit. Excess goes to every
    source still below its cap in proportion to its planned targets, repeated
    until nothing is left. The total never changes. Raises if the caps
    cannot hold the budget.
    """
    alloc = {k: v if caps[k] is None else min(v, caps[k]) for k, v in planned.items()}
    excess = sum(planned.values()) - sum(alloc.values())
    while excess:
        room = [k for k in planned if caps[k] is None or alloc[k] < caps[k]]
        weight = sum(planned[k] for k in room)
        if not weight:
            raise ValueError("the budget exceeds what the sources can supply")
        shares = largest_remainder({k: Fraction(excess * planned[k], weight) for k in room}, excess)
        moved = 0
        for k in room:
            add = shares[k] if caps[k] is None else min(shares[k], caps[k] - alloc[k])
            alloc[k] += add
            moved += add
        excess -= moved
    return alloc


def reconcile(plan, available, budget, max_passes):
    """Compare planned targets with one-pass supply, and propose one adjustment.

    plan is [{source, kind, targets}] from the Step 45 file. available maps
    each source to the targets one pass supplies. Planned targets are scaled
    to budget in the plan's proportions (unchanged at 330,432,000). A
    source's cap is max_passes times its supply, except OPEN_SOURCES, whose
    local count is only a sample. The adjustment is for owner review only.
    """
    planned = scale({item["source"]: item["targets"] for item in plan}, budget)
    caps = {k: None if k in OPEN_SOURCES else max_passes * available[k] for k in planned}
    adjusted = redistribute(planned, caps)
    rows = []
    for item in plan:
        k = item["source"]
        rows.append({"source": k, "kind": item["kind"], "planned_targets": planned[k],
                     "one_pass_targets": available[k], "cap_targets": caps[k],
                     "passes_needed": round(planned[k] / available[k], 4),
                     "shortfall": 0 if caps[k] is None else max(0, planned[k] - caps[k]),
                     "adjusted_targets": adjusted[k],
                     "adjusted_passes": round(adjusted[k] / available[k], 4)})
    return {"budget_targets": budget, "max_passes": max_passes, "sources": rows,
            "shortfall": sum(r["shortfall"] for r in rows),
            "adjusted_total": sum(adjusted.values())}


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def require_pin(path, expected, name):
    """Stop before counting if a local input differs from its committed hash."""
    if s45.sha256_file(path) != expected:
        raise SystemExit(f"{name}: SHA-256 differs from the committed record")


def local_rows(key, data_dir):
    """Return {split: rows} for a Step 45 source without any download.

    s45.fetch downloads missing files, so check presence first. Existing
    files are verified against their pinned size and SHA-256 by fetch.
    """
    source = next(s for s in s45.SOURCES if s["key"] == key)
    for path, _, _ in source["files"]:
        if not (Path(data_dir) / source["repo"].replace("/", "__") / path).exists():
            raise SystemExit(f"missing {key} download; run the Step 45 survey first")
    return s46.source_rows(key, data_dir)


def jsonl_texts(path, source=None):
    """Yield texts from a JSONL file, optionally only rows of one source."""
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if source is None or row.get("source") == source:
                yield row["text"]


class Encoder:
    """Batch encoding with the Hugging Face tokenizer plus a reference check.

    Typed special-token names stay ordinary text, as in Step 48. The first
    PARITY_SAMPLE texts offered for checking per source are re-encoded with
    bpe.py; any difference stops the run.
    """

    def __init__(self, path):
        self.hf = s46.load_hf(path)
        self.ref = bpe.Tokenizer.from_file(path)
        self.checked = {}

    def encode(self, texts):
        """Return one ID list per text, in order."""
        ids = []
        for i in range(0, len(texts), BATCH):
            ids.extend(e.ids for e in self.hf.encode_batch(texts[i:i + BATCH], add_special_tokens=False))
        return ids

    def check(self, source, texts, ids):
        """Compare up to PARITY_SAMPLE more texts of a source with bpe.py."""
        done = self.checked.get(source, 0)
        for text, got in list(zip(texts, ids))[:max(0, PARITY_SAMPLE - done)]:
            if self.ref.encode(text.encode("utf-8")) != got:
                raise SystemExit(f"{source}: bpe.py differs from Hugging Face")
            done += 1
        self.checked[source] = done


# ---------------------------------------------------------------------------
# Counting
# ---------------------------------------------------------------------------
def count_pairs(key, pairs, protection, encoder):
    """Count one pair source after protection and the 256-position fit test."""
    entry = {"train_rows": len(pairs), "excluded": dict.fromkeys(Protection.RULES, 0),
             "empty_prompt_or_answer": 0, "too_long": 0, "fitting_examples": 0,
             "framed_tokens": 0, "prompt_tokens": 0, "answer_tokens": 0,
             "targets_all": 0, "targets_answer": 0}
    kept = []
    for pair in pairs:
        why = protection.reason(pair.text, key, pair.question)
        if why:
            entry["excluded"][why] += 1
        elif not pair.prompt or not pair.answer:
            entry["empty_prompt_or_answer"] += 1
        else:
            kept.append(pair)
    prompts = encoder.encode([p.prompt for p in kept])
    answers = encoder.encode([p.answer for p in kept])
    joined = encoder.encode([p.text for p in kept])
    separator = encoder.encode([SEPARATOR])[0]
    # Checking the joined text also covers both parts, since the joined IDs
    # must equal prompt + separator + answer below.
    encoder.check(key, [p.text for p in kept], joined)
    for p_ids, a_ids, j_ids in zip(prompts, answers, joined):
        # Encoding the parts separately must give the same IDs as encoding
        # the joined text, or the prompt/answer boundary would be ambiguous.
        if j_ids != p_ids + separator + a_ids:
            raise SystemExit(f"{key}: joined encoding differs from its parts")
        ids, counts = frame(p_ids, separator, a_ids, encoder.ref.bos_id, encoder.ref.eos_id)
        if len(ids) > CONTEXT:
            entry["too_long"] += 1
            continue
        entry["fitting_examples"] += 1
        entry["prompt_tokens"] += len(p_ids)
        entry["answer_tokens"] += len(a_ids)
        for name, value in counts.items():
            entry[name] += value
    return entry


def count_documents(key, texts, protection, encoder, sample=False):
    """Count one document source after protection.

    Documents are framed BOS + text + EOS and packed end to end into
    256-position windows, as in Step 34. Each framed ID is then one target,
    apart from one per packed stream and the unfilled tail window, which are
    left to the packer and ignored here.
    """
    entry = {"train_rows": 0, "excluded": dict.fromkeys(Protection.RULES[:2], 0),
             "documents": 0, "text_bytes": 0, "tokens": 0, "framed_tokens": 0}
    batch = []

    def flush():
        ids = encoder.encode(batch)
        encoder.check(key, batch, ids)
        for text, got in zip(batch, ids):
            entry["documents"] += 1
            entry["text_bytes"] += len(text.encode("utf-8"))
            entry["tokens"] += len(got)
            entry["framed_tokens"] += len(got) + 2
        batch.clear()

    for text in texts:
        entry["train_rows"] += 1
        why = protection.reason(text)
        if why:
            entry["excluded"][why] += 1
            continue
        batch.append(text)
        if len(batch) == BATCH:
            flush()
    if batch:
        flush()
    entry["tokens_per_byte"] = round(entry["tokens"] / entry["text_bytes"], 5)
    entry["targets"] = entry["framed_tokens"]
    entry["local_sample_only"] = sample
    return entry


def totals(entries, keys):
    """Sum the numeric pair counts of several sources."""
    names = ("fitting_examples", "framed_tokens", "prompt_tokens", "answer_tokens",
             "targets_all", "targets_answer")
    return {n: sum(entries[k][n] for k in keys) for n in names}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def build(args):
    """Verify every input, rebuild holdouts, count and reconcile. Return the record."""
    import tokenizers
    if tokenizers.__version__ != "0.23.3":
        raise SystemExit("use training/requirements-tokenizer.txt (tokenizers 0.23.3)")

    # Pins. The plan file must be byte-identical to the one Step 46 used.
    step46 = json.loads(STEP46.read_text())
    step48 = json.loads(STEP48.read_text())
    step30 = json.loads(STEP30.read_text())
    frozen = s45.sha256_file(TOKENIZER)
    v02 = next(t for t in step46["tokenizers"] if t["vocab_size"] == VOCAB)
    if not frozen == step48["tokenizer_sha256"] == v02["sha256"]:
        raise SystemExit("tokenizer differs from the Step 48 freeze")
    mix_sha = s45.sha256_file(MIX)
    if mix_sha != step46["mix_sha256"]:
        raise SystemExit("the Step 45 plan changed since Step 46")
    prompts_sha = s45.sha256_file(PROMPTS)
    corpus = Path(args.corpus)
    if (json.loads((corpus / "corpus.json").read_text()) != step46["corpus"] or
            prompts_sha != step46["corpus"]["protected_prompts_sha256"]):
        raise SystemExit("Step 46 corpus manifest or prompts differ from the record")
    for name in ("holdout", "train"):
        require_pin(corpus / f"{name}.jsonl", step46["corpus"][name]["sha256"], f"Step 46 {name}")
    for split in ("train", "validation"):
        require_pin(Path(args.splits) / f"{split}.jsonl", step30["splits"][split]["sha256"],
                    f"SimpleStories {split}")
    mix = json.loads(MIX.read_text())
    plan = mix["plans"][mix["chosen"]]["sources"]
    if mix["chosen"] != "standard" or mix["context_positions"] != CONTEXT:
        raise SystemExit("expected the standard plan at 256 positions")

    index = PromptIndex((c["id"], c["prompt"]) for c in json.loads(PROMPTS.read_text())["cases"])
    encoder = Encoder(TOKENIZER)
    if len(encoder.ref) != VOCAB or encoder.encode([SEPARATOR])[0] != [200]:
        raise SystemExit("unexpected vocabulary or separator ID")
    saved_holdout = {}
    with open(corpus / "holdout.jsonl", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            saved_holdout.setdefault(row["source"], []).append(row["text"])

    # Rebuild pair holdouts: official non-training splits plus the salted
    # Dolly share, minus Step 44 prompt copies, exactly as Step 46 wrote them.
    holdouts, train_pairs, questions = {}, {}, {}
    for key in PAIR_SOURCES:
        print(f"pairs {key}", file=sys.stderr)
        held, train = [], []
        for split, rows in sorted(local_rows(key, args.data).items()):
            for pair in source_pairs(key, rows, split):
                if split != "train" or (key == "dolly" and s46.held_out(key, pair.text)):
                    held.append(pair)
                else:
                    train.append(pair)
        kept = [p for p in held if not index.scan(p.text)]
        holdouts[key] = {"rows": len(kept), "step44_prompt_dropped": len(held) - len(kept),
                         "matches_step46": [p.text for p in kept] == saved_holdout[key]}
        questions[key] = [p.question for p in kept]
        train_pairs[key] = train

    # Rebuild document holdouts where the inputs are local. Cosmopedia v2's
    # held-out rows come from a remote shard, so the saved rows are used.
    doc_rows = {}
    for key in ("wikipedia_simple", "cosmopedia_khanacademy"):
        print(f"documents {key}", file=sys.stderr)
        texts = [r["text"] for r in local_rows(key, args.data)["train"]]
        held = [t for t in texts if s46.held_out(key, t)]
        kept = [t for t in held if not index.scan(t)]
        holdouts[key] = {"rows": len(kept), "step44_prompt_dropped": len(held) - len(kept),
                         "matches_step46": kept == saved_holdout[key]}
        doc_rows[key] = [t for t in texts if not s46.held_out(key, t)]
    validation = [t for t in jsonl_texts(Path(args.splits) / "validation.jsonl") if not index.scan(t)]
    holdouts["simplestories"] = {"rows": len(validation), "step44_prompt_dropped": 0,
                                 "matches_step46": validation == saved_holdout["simplestories"]}
    holdouts["cosmopedia_v2"] = {"rows": len(saved_holdout["cosmopedia_v2"]), "step44_prompt_dropped": None,
                                 "matches_step46": None, "note": "taken from the Step 46 corpus file"}
    if not all(h["matches_step46"] is not False for h in holdouts.values()):
        raise SystemExit("rebuilt holdouts differ from Step 46")

    # Reproduce the Step 46 Mix 8,192 pair counts before any new exclusion.
    reproduction = {}
    for key in PAIR_SOURCES:
        texts = [p.text for p in train_pairs[key] if not index.scan(p.text)]
        lengths = [len(ids) + 2 for ids in encoder.encode(texts)]
        fit = [n for n in lengths if n <= CONTEXT]
        got = {"examples": len(texts), "fit_context": len(fit), "fit_framed_tokens": sum(fit)}
        reproduction[key] = dict(got, matches_step46=got == v02["pairs_train"][key])
    if not all(r["matches_step46"] for r in reproduction.values()):
        raise SystemExit("could not reproduce the Step 46 pair counts")

    # Protect every saved held-out row (all sources) and, per pair source,
    # its held-out questions. Step 44 prompts were already dropped above.
    protection = Protection(index, [t for texts in saved_holdout.values() for t in texts], questions)
    pairs = {key: count_pairs(key, train_pairs[key], protection, encoder) for key in PAIR_SOURCES}

    documents = {}
    for key in ("wikipedia_simple", "cosmopedia_khanacademy"):
        print(f"counting {key}", file=sys.stderr)
        documents[key] = count_documents(key, doc_rows[key], protection, encoder)
    print("counting simplestories", file=sys.stderr)
    documents["simplestories"] = count_documents(
        "simplestories", jsonl_texts(Path(args.splits) / "train.jsonl"), protection, encoder)
    print("counting cosmopedia_v2", file=sys.stderr)
    documents["cosmopedia_v2"] = count_documents(
        "cosmopedia_v2", jsonl_texts(corpus / "train.jsonl", "cosmopedia_v2"), protection, encoder,
        sample=True)

    # Supply per pass. Pairs use the all-positions policy, the basis on
    # which Step 45 budgeted pair targets; documents use framed tokens.
    available = {k: pairs[k]["targets_all"] for k in PAIR_SOURCES}
    available.update({k: documents[k]["targets"] for k in DOCUMENT_SOURCES})
    v01_parameters, v02_parameters = s46.parameters(4096), s46.parameters(VOCAB)
    if TARGETS_PER_PARAMETER * v01_parameters != mix["budget_targets"]:
        raise SystemExit("plan budget no longer equals 20 targets per v0.1 parameter")

    return {
        "step": 49, "date": "2027-01-02", "status": "planning only; no training authorized",
        "inputs": {
            "tokenizer": {"path": str(TOKENIZER.relative_to(ROOT)), "sha256": frozen,
                          "version": "manti-v0.2", "vocab_size": VOCAB,
                          "tokenizers": tokenizers.__version__},
            "mix": {"path": str(MIX.relative_to(ROOT)), "sha256": mix_sha, "plan": mix["chosen"],
                    "unchanged_since_step46": True},
            "protected_prompts": {"file": str(PROMPTS.relative_to(ROOT)), "sha256": prompts_sha,
                                  "cases": len(index.prompts), "window_words": PROMPT_NGRAM,
                                  "threshold": NEAR_THRESHOLD},
            "records": {p.name: s45.sha256_file(p) for p in (STEP30, STEP46, STEP48)},
            "step46_corpus": {n: step46["corpus"][n]["sha256"] for n in ("holdout", "train")},
            "simplestories_train_sha256": step30["splits"]["train"]["sha256"],
            "holdout_salt": s46.SALT.decode(), "holdout_per_mille": s46.HOLDOUT_PER_MILLE,
        },
        "framing": {
            "pair": "BOS + prompt + separator + answer + EOS, kept whole or dropped",
            "separator": SEPARATOR, "separator_ids": encoder.encode([SEPARATOR])[0],
            "bos_id": encoder.ref.bos_id, "eos_id": encoder.ref.eos_id,
            "context_positions": CONTEXT, "fields": {k: {"prompt": list(p), "answer": a}
                                                     for k, (p, a) in PAIR_FIELDS.items()},
            "targets_all": "positions 0 to n-2 predict IDs 1 to n-1: prompt, separator, answer and EOS",
            "targets_answer": "positions from the last separator ID to n-2 predict the answer and EOS",
            "document": "BOS + text + EOS packed end to end into 256-position windows; targets = framed IDs",
        },
        "protection": {"rules": list(Protection.RULES),
                       "heldout_rows": sum(len(t) for t in saved_holdout.values()),
                       "private_test_set": "not yet written; apply the same rules once it exists"},
        "holdouts": holdouts,
        "step46_reproduction": reproduction,
        "pairs": pairs,
        "pair_totals": totals(pairs, PAIR_SOURCES),
        "human_instructions": totals(pairs, INSTRUCTION_SOURCES),
        "documents": documents,
        "parity": {"reference": "training/tokenizer/bpe.py", "checked": dict(sorted(encoder.checked.items())),
                   "mismatches": 0},
        "budget": {
            "basis": mix["budget_basis"], "targets_per_parameter": TARGETS_PER_PARAMETER,
            "parameters": {"v0.1": v01_parameters, "manti-v0.2": v02_parameters},
            "supply_policy": "pairs: targets_all per pass; documents: framed IDs per pass",
            "open_sources": {k: "local Step 46 sample only; no cap applied" for k in OPEN_SOURCES},
            "plan": reconcile(plan, available, mix["budget_targets"], mix["max_epochs"]),
            "alternative": reconcile(plan, available, TARGETS_PER_PARAMETER * v02_parameters,
                                     mix["max_epochs"]),
        },
    }


def main(argv=None):
    """Parse paths, build the record and print it as JSON."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data/step45/raw")
    parser.add_argument("--splits", type=Path, default=s46.SPLITS, help="Step 29 split folder")
    parser.add_argument("--corpus", type=Path, default=ROOT / "data/step46/corpus")
    args = parser.parse_args(argv)
    json.dump(build(args), sys.stdout, indent=1, ensure_ascii=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
