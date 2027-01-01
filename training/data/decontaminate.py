"""Find training documents that copy or nearly copy held-out prompts.

Step 45. The Step 44 development prompts are public, and later answer and
instruction tests must stay unseen. Data preparation calls this module on
every candidate document and drops a document that matches a protected
prompt. Step 45 itself only counts the matches to compare sources.

Short prompts need a different rule from the 13-word story check in
training/data/simplestories.py: most Step 44 prompts have 3–20 words, so a
13-word window would never fire for half of them. Here each prompt uses
windows of min(PROMPT_NGRAM, prompt length) words, and a document matches
when it contains at least NEAR_THRESHOLD of that prompt's distinct windows.

This removes copies of the question text, not the underlying fact. A
Wikipedia sentence "Ankara is the capital of Turkey" does not match "What is
the capital of Turkey?" unless it shares enough of the question's words in
order. Learning facts from general text is the purpose of training.

Standard library only, so the host test suite runs without data packages.
"""

import re
import unicodedata

# ---------------------------------------------------------------------------
# Matching parameters. Changing them changes which documents are dropped, so
# a data preparation record must store the values it used.
# ---------------------------------------------------------------------------
PROMPT_NGRAM = 8
NEAR_THRESHOLD = 0.5

# Unicode word characters. Unlike the ASCII rule used for SimpleStories,
# this keeps "türkiye" as one word, since the new sources are not ASCII-only.
_WORD = re.compile(r"\w+")


def words(text):
    """Return NFKC-normalized, case-folded word runs from text.

    NFKC maps compatibility forms (full-width letters, ligatures) onto their
    plain letters and casefold removes case, so "Türkiye", "TÜRKIYE",
    "TÜRKİYE" and a decomposed "Tu\\u0308rkiye" all give "türkiye".
    Punctuation and spacing are ignored. Underscores count as word
    characters under \\w and are kept, which is harmless for prose.

    Case folding turns the Turkish dotted capital "İ" into "i" plus a
    combining dot above (U+0307). No precomposed letter absorbs that dot, so
    \\w would split the word there. After NFC, any U+0307 left over follows a
    letter with no precomposed dotted form, so it is dropped.
    """
    folded = unicodedata.normalize("NFC", unicodedata.normalize("NFKC", text).casefold())
    return _WORD.findall(folded.replace("\u0307", ""))


def windows(tokens, n):
    """Return the set of n-word tuples in tokens. Empty if tokens is shorter."""
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


class PromptIndex:
    """Index of protected prompts for scanning many documents.

    prompts is an iterable of (prompt_id, text). A prompt with no words
    cannot be protected and raises ValueError, because silently ignoring it
    would let its copies through. scan() reports, for each matched prompt,
    the fraction of its windows present and whether the complete prompt
    word sequence occurs contiguously in the document.
    """

    def __init__(self, prompts, n=PROMPT_NGRAM, threshold=NEAR_THRESHOLD):
        if n < 1:
            raise ValueError("window size must be at least 1")
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        self.n, self.threshold = n, threshold
        self.prompts = {}      # prompt_id -> tuple of words
        self._windows = {}     # prompt_id -> set of its windows
        self._lookup = {}      # window size -> {window: set of prompt ids}
        self._needs = []       # (prompt_id, frozenset of words) per window
        for prompt_id, text in prompts:
            if prompt_id in self.prompts:
                raise ValueError(f"duplicate prompt id {prompt_id!r}")
            tokens = tuple(words(text))
            if not tokens:
                raise ValueError(f"prompt {prompt_id!r} has no words")
            size = min(n, len(tokens))
            grams = windows(tokens, size)
            self.prompts[prompt_id] = tokens
            self._windows[prompt_id] = grams
            table = self._lookup.setdefault(size, {})
            for gram in grams:
                table.setdefault(gram, set()).add(prompt_id)
                self._needs.append((prompt_id, frozenset(gram)))

    def scan(self, text):
        """Return {prompt_id: (fraction, contiguous)} for prompts at or above the threshold.

        fraction is the share of the prompt's distinct windows found in the
        document. contiguous is True when the whole prompt word sequence
        appears in order. A prompt shorter than the window size has a single
        window, so its fraction is 0 or 1 and equals contiguous.
        """
        tokens = words(text)
        # Prefilter: a document can only contain a window if it contains
        # every word of that window. Set tests are much cheaper than sliding
        # windows, and most documents fail them for every prompt. This never
        # rejects a real match, so results are identical without it.
        present = set(tokens)
        if not any(need <= present for _, need in self._needs):
            return {}
        found = {}
        # Slide one window size at a time. Only sizes used by some prompt are
        # visited, so the cost is O(document words x distinct sizes).
        for size, table in self._lookup.items():
            for i in range(len(tokens) - size + 1):
                ids = table.get(tuple(tokens[i:i + size]))
                if ids:
                    gram = tuple(tokens[i:i + size])
                    for prompt_id in ids:
                        found.setdefault(prompt_id, set()).add(gram)
        result = {}
        for prompt_id, grams in found.items():
            fraction = len(grams) / len(self._windows[prompt_id])
            if fraction >= self.threshold:
                result[prompt_id] = (fraction, _contains(tokens, self.prompts[prompt_id]))
        return result


def _contains(tokens, sequence):
    """True if sequence occurs as a contiguous run inside tokens."""
    size = len(sequence)
    first = sequence[0]
    return any(tokens[i] == first and tuple(tokens[i:i + size]) == sequence
               for i in range(len(tokens) - size + 1))
