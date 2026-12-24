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
