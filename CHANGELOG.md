# Changelog

## Checkpoint 1
- Implemented reusable CLIP frame index, exact cosine retrieval and timestamp-based evidence export.
- Added command-line argument validation, persisted metadata, deterministic ranking, and query/index timing.
- Added synthetic engineering tests and evaluated the supplied query set.

## Checkpoint 2
- Extended the query corpus to four videos and 13 queries; preserved the frozen checkpoint-1 baseline and actual timings.
- Added six overlapping crop views, aligned regional index, region score fusion and descriptive text ensemble.
- Saved raw, selected, exploratory attribute and motion-crop comparisons; documented negative results and prior-query regressions.
- Added side-by-side top-1 evidence generation and ten total automated engineering tests.

## Checkpoint 3
- Froze and ran the checkpoint-2 ranker on all 20 combined queries before changing search.
- Added generic facet, leading-entity and alternate-color evidence verification with calibrated gates and exact NOT_FOUND output.
- Kept the original index schema and non-rejecting modes; saved the calibration split, initial and final configurations, evaluation and timing.
- Added six verification tests (16 total) and paired evidence for the 20 queries.

## Checkpoint 4
- Combined all 24 official public queries; retained checkpoints 1–3.
- Added deterministic before/after event parsing, ordered within-clip anchor constraints and target timestamp selection.
- Added bounded in-process batch text-embedding LRU; no cached answers, no change to index schema.
- Added reproducible cold/three-pass benchmark and chronological evidence visualization, plus seven automated tests (23 total).
