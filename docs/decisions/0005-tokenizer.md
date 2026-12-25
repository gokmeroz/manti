# ADR 0005 · Byte-level BPE tokenizer for the first Mantı checkpoint (#44)

2026-12-25 · Step 30 · Desktop

**Status:** Accepted on 2026-12-25. The owner chose the library and,
after reading the comparison below, the 4,096-piece vocabulary.

## Context

The model reads token IDs, not letters. Step 30 trains the tokenizer that
turns story text into IDs for training (Steps 31–34) and that the PSP must
reproduce exactly when people type their own openings (Step 37). Once a
model is trained, the tokenizer cannot change: every ID would change meaning.

Requirements from AGENTS.md §6.5 and §7 and issue #44:

- byte-capable, so any input can be encoded,
- trained on the Step 29 training split only,
- a 4K against 8K comparison of coverage and tokens per byte,
- loadable by standard Hugging Face tools without remote code,
- simple enough to reimplement in portable C for the PSP.

## Decision

1. **Library.** Train with Hugging Face `tokenizers` **0.23.3**, pinned in
   [requirements-tokenizer.txt](../../training/requirements-tokenizer.txt).
   Version 1.0 removed training and only loads and runs tokenizers. The
   `tokenizer.json` that 0.23.3 writes is the format 1.0 and `transformers`
   read.
2. **Model.** Byte-level BPE. The 256 byte values are always in the
   vocabulary, so there is no unknown token and every byte sequence,
   including invalid UTF-8, has an encoding. No dropout, no normalizer,
   no post-processor.
3. **Pre-tokenizer.** GPT-2's split rule with every character class written
   in ASCII (contractions, optional space plus letters, optional space plus
   digits, optional space plus other bytes, and whitespace runs). See
   `PATTERN` in [bpe.py](../../training/tokenizer/bpe.py). Non-ASCII bytes
   all fall in the "other" class, so a UTF-8 character is never split
   between pre-tokens and the C encoder needs no Unicode tables. The
   training data is ASCII-only (Step 29), so this loses nothing there.
4. **Special tokens.** `<|bos|>` = 0 and `<|eos|>` = 1, the only special
   tokens. Training sequences are BOS + story + EOS; prompts start with
   BOS. Specials are added by ID only. Typed text reading `<|eos|>` is
   encoded as ordinary bytes, so it cannot end a story early.
5. **Reference.** [bpe.py](../../training/tokenizer/bpe.py) reimplements
   encoding and decoding with the standard library. CI tests it without
   extra packages, and it is the specification for the Step 37 C encoder.
   It refuses any `tokenizer.json` with settings it does not implement.

## Alternatives

- **SentencePiece (unigram or BPE with byte fallback).** Common in LLaMA
  models, but its normalizer and whitespace marker are harder to match in
  C, and the owner chose Hugging Face `tokenizers`.
- **GPT-2's Unicode pattern unchanged.** Standard, but `\p{L}` and `\p{N}`
  need Unicode category tables on the PSP. For letters, digits,
  punctuation, spaces, tabs and newlines it splits the same way as our
  pattern.
- **A post-processor that adds BOS.** `AutoTokenizer` would then add BOS
  automatically. Rejected for now so that the file maps text to IDs and
  nothing else, as the reference and C encoder do. Step 35 can describe
  BOS and EOS in a separate `tokenizer_config.json` without changing the
  frozen file.
- **A pad token.** Not needed: training packs stories into full
  sequences. Adding one later would change the vocabulary size, so this is
  decided now.

## Comparison

Both candidates were trained on the full training split with the same
settings and measured on the 21,281 validation stories (26,372,990 bytes).
Parameter counts use the small prototype in AGENTS.md §6.2 (width 384,
tied embeddings). Full values are in the
[Step 30 record](../../benchmarks/results/2026-12-25_step30_tokenizer.json).

| | 4,096 pieces | 8,192 pieces |
| --- | ---: | ---: |
| Validation tokens | 6,296,307 | 6,032,085 (−4.2%) |
| Tokens per byte | 0.23874 | 0.22872 |
| Words encoded as one token | 95.1% | 98.7% |
| Tokens per word | 1.074 | 1.019 |
| Tokens that are a single letter | 1.6% | 0.6% |
| Median story, with BOS and EOS | 277 tokens | 265 tokens |
| Stories that fit in 256 tokens | 45.4% | 47.9% |
| Step 28 fixture (1,052 bytes) | 295 tokens | 280 tokens |
| Embedding parameters | 1,572,864 | 3,145,728 |
| Prototype total | 16,521,600 | 18,094,464 |
| Embedding share | 9.5% | 17.4% |
| IDs never seen in validation | 225 | 446 |
| Reference mismatches (stories) | 0 | 0 |

Doubling the vocabulary saves only 4.2% of tokens because the 4K
tokenizer already encodes 95% of the words as one token. It costs 1.57M
extra parameters. The tied output layer also does twice the work for
every generated token on the PSP, so a whole story would probably take
longer, not shorter. That is an estimate from operation counts, not a
measurement.

**Chosen: 4,096 pieces.** It keeps the proposed 16.52M model unchanged.
About 17% of tokens are single bytes in both candidates, mostly
punctuation and newlines that no merge can shorten.

## Consequences

- The frozen file is
  [training/tokenizer/manti-v0.1/tokenizer.json](../../training/tokenizer/manti-v0.1/tokenizer.json).
  Its SHA-256 is in the
  [Step 30 record](../../benchmarks/results/2026-12-25_step30_tokenizer.json)
  and checked by `tests/test_tokenizer.py`.
- Hugging Face users must set `encode_special_tokens = True` to match the
  reference on text that contains `<|bos|>` or `<|eos|>`. The setting is
  not stored in `tokenizer.json`. All other text gives identical IDs.
- Text is encoded as given. The PSP does not normalize Unicode, so
  decomposed accents encode differently from composed ones. Training text
  was NFC-normalized in Step 29.
- A paragraph break (`\n\n`) costs two tokens, as in GPT-2, because the
  whitespace rule separates the newlines.
- Only 84 byte values occur in the training stories, so 172 byte tokens
  never appear in training. Their embeddings will stay near their initial
  values. They exist so that
  unusual input still encodes.
