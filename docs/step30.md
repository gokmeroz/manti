# Step 30 · Train and freeze the tokenizer

[Issue #44](https://github.com/gokmeroz/manti/issues/44). The decisions are
in [ADR 0005](decisions/0005-tokenizer.md). This step trains the
tokenizer only. No model is trained.

## What was built

| File | Role |
|---|---|
| [train.py](../training/tokenizer/train.py) | Trains candidates with Hugging Face `tokenizers`, compares them, freezes the chosen one and writes the record |
| [bpe.py](../training/tokenizer/bpe.py) | Standard-library encoder and decoder. CI tests it, and it specifies the Step 37 C encoder |
| [manti-v0.1/tokenizer.json](../training/tokenizer/manti-v0.1/tokenizer.json) | The frozen tokenizer, 4,096 pieces |
| [tokenizer_parity.json](../tests/fixtures/tokenizer_parity.json) | 33 input/ID pairs for the native encoder |
| [test_tokenizer.py](../tests/test_tokenizer.py) | 14 host tests, standard library only |
| [Record](../benchmarks/results/2026-12-25_step30_tokenizer.json) | Hashes, settings, comparison and token counts per split |

## Method

1. **Check the input.** Every command checks the size and SHA-256 of each
   split against the [Step 29 record](../benchmarks/results/2026-12-25_step29_simplestories.json)
   and stops on a mismatch.
2. **Train two candidates** on the training split only, with 4,096 and
   8,192 pieces: byte-level BPE, the two special tokens `<|bos|>` (0) and
   `<|eos|>` (1), the full 256-byte alphabet and the ASCII pre-tokenizer
   in ADR 0005. Each run took 135–145 seconds on an Apple Silicon Mac.
3. **Repeat each training run.** Both repeats produced byte-identical
   files.
4. **Compare on the validation split** (21,281 stories): tokens per byte,
   word coverage, story length in tokens, unused IDs and the parameter
   cost of the embedding table. The evaluation split was not used for the
   choice.
5. **Check the reference.** `bpe.py` encoded every validation story with
   both candidates. Its IDs matched Hugging Face in all 21,281 stories each.
6. **Freeze** the owner's choice, 4,096 pieces. Count tokens in all three
   splits and write the parity fixtures.

## Results

The full comparison table is in [ADR 0005](decisions/0005-tokenizer.md#comparison).
In short, 8K pieces saved only 4.2% of tokens and doubled the embedding
table to 3.15M parameters, so the owner chose 4K.

Frozen file: 267,495 bytes, SHA-256
`2474d1bd73f90984801b74c652c946339acdecbda26b3b3afb94c0669655b956`.
256 byte tokens, 3,838 merges, two special tokens.

| Split | Stories | Text bytes | Tokens | With BOS and EOS | Tokens per byte |
|---|---:|---:|---:|---:|---:|
| Training | 2,094,387 | 2,586,961,206 | 617,734,116 | 621,922,890 | 0.23879 |
| Validation | 21,281 | 26,372,990 | 6,296,307 | 6,338,869 | 0.23874 |
| Evaluation | 21,371 | 26,396,193 | 6,305,217 | 6,347,959 | 0.23887 |

- **Token budget.** 618M training tokens is about 37 tokens per parameter
  for the 16.52M prototype. The 20-per-parameter heuristic in ADR 0004
  asks for about 330M. Step 33 decides the real budget.
- **Story length.** The median validation story is 277 tokens with BOS
  and EOS. 45.4% fit in 256 tokens and 91.4% in 512. A 256-token training
  context will cut most stories into pieces. Step 32 decides how.
- **Byte values.** The training stories use 84 of the 256 byte values.
  The other 172 byte tokens stay untrained but keep any input encodable.

## Parity fixtures

[tokenizer_parity.json](../tests/fixtures/tokenizer_parity.json) holds 29
text cases produced by Hugging Face `tokenizers` and checked against the
reference. They cover empty input, single and repeated spaces, leading
and trailing spaces, newlines, tabs, CRLF, all six ASCII whitespace
bytes, contractions, quotes, digits, control bytes, accented Latin,
Turkish, CJK, emoji, non-ASCII spaces, text reading `<|bos|>` and
`<|eos|>`, and the whole Step 28 fixture. Four more cases are invalid
UTF-8, which only the byte-level reference accepts, including every byte
value 0–255. IDs exclude BOS and EOS. Step 37 must reproduce all 33.

## Reproduce

```sh
.venv/bin/pip install -r training/requirements-tokenizer.txt
T=training/tokenizer/train.py
.venv/bin/python -I $T train --vocab 4096 --out data/tokenizer/bpe4096/tokenizer.json
.venv/bin/python -I $T train --vocab 4096 --out data/tokenizer/bpe4096-repeat/tokenizer.json
.venv/bin/python -I $T train --vocab 8192 --out data/tokenizer/bpe8192/tokenizer.json
.venv/bin/python -I $T compare data/tokenizer/bpe4096/tokenizer.json \
  data/tokenizer/bpe8192/tokenizer.json --out data/tokenizer/comparison.json
.venv/bin/python -I $T freeze data/tokenizer/bpe4096/tokenizer.json \
  --repeat data/tokenizer/bpe4096-repeat/tokenizer.json \
  --comparison data/tokenizer/comparison.json \
  --record benchmarks/results/2026-12-25_step30_tokenizer.json
python3 -B -m unittest tests.test_tokenizer -v
```

The Step 29 splits must be present (see [Step 29](step29.md)). Candidates
go to the ignored `data/tokenizer/`. `freeze` overwrites the committed
tokenizer, fixtures and record. If the hash in the record changes, the
tokenizer has changed and every later step needs a new version.

## Limits

- `AutoTokenizer` from `transformers` 5.27.1 loaded the 4K candidate and
  matched the reference on three test strings in a throwaway environment. It
  does not yet know which tokens are BOS and EOS. Step 35 adds a
  `tokenizer_config.json` for that, without changing the frozen file.
- Hugging Face encodes literal `<|eos|>` in text as the special token
  unless `encode_special_tokens = True` is set. The reference never does.
- Quality per vocabulary size can only be judged after training a model.
  This comparison uses token statistics and parameter cost.
- No PSP code changed. The native encoder is Step 37.
