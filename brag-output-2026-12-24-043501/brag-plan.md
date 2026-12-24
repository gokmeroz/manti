# Brag Plan: Mantı

## What is this app?
A language model that writes short stories on a PSP-3006, fully offline.

## The angle
Small parcel, rich filling. Follow one real session on the handheld, then pull back to a shelf: solid cards work today, dashed cards are planned. Everything folds into one mantı.

## Hook
"Most AI needs a data center." Then: "This one needs a PSP."

## User flow worth showing
Browse five openings, press X on "Spider-Man lost his mask", the story writes itself, pauses, X keeps it going, the end.

## Tone
- Preset: default, with polished restraint
- Creative direction: a warm story lamp inside an old handheld
- Interpretation: calm camera, one joke from the model itself (Mr. Bongo), no hype

## Format: landscape, 1920x1080, 30 fps
## Duration: 25 s

## Visual identity (from apps/manti-psp/app.c)
- Background #16100a to #2a190f, panel #3a2618
- Text dough #f6ead2, tan #e0c296, accent saffron #f2aa34
- Font: Nunito (OFL), the same as the app
- Strongest element: the real 480x272 screens, scaled by whole numbers

## Storyboard
| # | Time | Scene | Motion |
|---|---|---|---|
| 1 | 0-3.7 | Hook, two lines | Second line lands at 2.12 |
| 2 | 3.7-12.65 | Real app on a drawn handheld | Lands 4.23. Menu presses 4.75-5.80, X at 6.34, push in, 97 real frames with two real pauses |
| 3 | 12.65-17.1 | "Today": three real screens | The story screen shrinks into the first card. Cards at 13.70 and 14.76 |
| 4 | 17.1-21.06 | "Next": four dashed cards, labelled "planned, not built yet" | Pan along one shelf, solid line becomes dashed |
| 5 | 21.06-25 | All cards fly into the dough, it folds, name and tagline | Name lands at 22.64 |

## Claims and sources
- "Runs on a PSP", offline: benchmarks/results/2026-12-23_psp3006_step26.json, docs/hardware.md
- Screens and story text: output of the app code in tests/psp_ui_runner.c, sped up and labelled so on screen
- Model credit: stories260K, an external test model, named on screen
- Planned items: README.md roadmap and AGENTS.md section 3. They are candidates, not commitments
- The handheld drawing is an illustration without Sony marks

## Audio direction
- Music: happy-beats-business-moves-vol-9 (115 BPM), quiet bed, fade out in the last second
- Music cue guidance: strong cues 4.23 (device), 6.34 (X press), 12.65 (pull back)
- Audio-reactive treatment: subtle, the glow behind the device follows loudness
- SFX: a click for each press, soft key ticks while writing, card sounds for cards, one bell for the name

## Share copy
See share-copy.txt.
