# ADR 0007 · Pack framed stories and resume at update boundaries

Accepted for the Step 32 CPU check on 2026-12-26.

## Context

Only 45.4% of validation stories fit the prototype's 256 positions.
Truncating each story would systematically remove endings. Padding each
story separately would introduce unused positions and require masking.

## Decision

Within each split, concatenate BOS, story IDs and EOS in file order.
For a sequence length of T, take T + 1 IDs at offsets 0, T, 2T and so on.
Inputs exclude the last ID and targets exclude the first. A shared boundary
ID is predicted once and supplies the next window's first input. Positions
restart at zero in each window.

Shuffle complete training windows with a dedicated seeded Python generator.
Drop only the incomplete training tail of the selected stream. Score validation
in order, including its short tail, and divide summed loss by target count.
Attention can cross story boundaries within a window. EOS to BOS is a target.

Save at completed optimizer updates after advancing the cosine schedule.
Save the current permutation, cursor and RNG states alongside the model,
optimizer, scheduler, run settings, input hashes and metric history.
An explicit pause preserves the original schedule and validation cadence.

## Consequences

A restart repeats work since the last successful save. Saving mid-update
would also require gradient buffers and a microbatch cursor. Atomic replacement
keeps one completed checkpoint per run. The CPU check keeps the selected
prefix and permutation in memory. Revisit memory use before a large run.
Exact replay was checked in one local environment. Cross-device or
cross-version equality remains unverified.
