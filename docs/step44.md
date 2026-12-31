# Step 44 — Offline language evaluation

Mantı should answer questions, follow instructions and continue text coherently.
This desktop baseline measures the [first checkpoint](step34.md), trained on
1,048,576 SimpleStories targets. The model has 16,521,600 parameters.
The [INT8 export](step35.md) produced story fragments for both questions
and commands. None of the 24 generations reached EOS in 48 tokens.

| Task | Result | Method |
| --- | --- | --- |
| Facts | 0/8 | Normalized exact match |
| Reading comprehension | 0/4 | Normalized exact match |
| Instructions | 0/4 | Exact match after trimming outer whitespace |
| Explanations | 0/4 | Agent review against prompt rubrics |
| Continuations | 0/4 | Agent review against prompt rubrics |

[Prompts, accepted answers and rubrics](../benchmarks/configs/step44.json) ·
[Raw responses, IDs, stop reasons and hashes](../benchmarks/results/2026-12-30_step44_language.json)

For “What is the capital of Turkey?” the model began “A girl named Leo
sat on the edge of a small tree.” Neither capital prompt produced Ankara.
In read01 and read02, swapping which pen Lena kept changed the correct
answer from blue to red. The model produced the same 48 IDs for both.
Review of all 16 closed responses found no correct answers hidden in longer prose.

## Open response review

An explanation must accurately cover the points in its rubric. A continuation
must follow coherently from the opening, preserve the subject and meet the
case-specific action or discovery requirement. Ignore a trailing fragment at
the token limit. These judgments come from one agent reading the transcript.
The automatic score stays null for these cases.

| Case | Reason for failure |
| --- | --- |
| explain01 | Leo and a strange light replace any discussion of computers processing human language. |
| explain02 | The dialogue gives neither an NLP definition nor an example. |
| explain03 | The tree and stars do not explain Earth's rotation or sunlight. |
| explain04 | Repeated introductions of Mia omit both devices and their functions. |
| story01 | The suffix begins “a. A girl named Mia named Samuel” and abandons Mert without giving him an action. |
| story02 | The kitten “named a small map” and the narrative switches to a list of people. |
| story03 | A new “he” finds a box with no connection to Ada or her hidden key. |
| story04 | Finding a box and calling oneself a map does not address the stranded travelers' situation. |

## Reproduce

From the repository root with a C compiler, Python and the local Step 35
INT8 file in `models/manti-v0.1/`, run the following commands. The transcript
test also runs without weights and checks the saved evidence against the
frozen tokenizer, plan, export manifest and scoring rules.

```sh
out=$(mktemp -d)
python3 -B tests/check_language.py > "$out/language.json"
cmp "$out/language.json" benchmarks/results/2026-12-30_step44_language.json
python3 -B -m unittest discover -s tests -p test_language.py
```

Two local runs produced byte-identical JSON. The frozen Python tokenizer adds
BOS to each raw prompt. Each native C process loads the model and starts
with an empty cache. The decoder receives only the IDs, selects the highest
logit excluding BOS and stops at EOS or the budget. EOS remains in the ID
trace. Each prompt plus budget must fit 256 positions. The PSP app uses
seeded sampling, so its text can differ. This run measures no PSP behavior.

Short QA accepts listed answers after Unicode NFC, case folding, whitespace
collapse and removal of one final period, question mark or exclamation mark.
Valid unlisted paraphrases can miss. Inspect the raw text alongside each score.

By default the evaluator requires the INT8 SHA-256 recorded in Step 35.
Use `--model PATH` for another compatible export with the same token mapping.
The runner opens the file once per prompt. Keep it unchanged throughout
the run. The evaluator rejects a different digest at the end.
Keep the original record and compare each category separately. These public
development prompts are small and include related pairs. Exclude them and
near copies from training and reserve an independent test set before training.
The [evaluation tests](../tests/test_language.py) also check that a candidate
requires an explicit path and that a changed model fails verification.
