# Checkpoint 4 — Temporal ordering and repeated search

## Design and controlled comparison

All **24 public queries** in the supplied all_public.json were run against V1–V4. The four-video index is freshly built using the unchanged pinned CLIP ViT-B/32 image encoder: 224×224 letterboxing, 2 FPS global frames and six overlapping crops at 1 FPS. It is byte-identical to the earlier index (hashes in [index_identity.json](index_identity.json)). The previous verifier, model, region fusion, and threshold file were byte-checked against the Stage 3 ZIP. Non-temporal queries retain its exact outputs.

For explicit before/after queries, parse the requested target and independent anchor phrase(s), resolve simple “there” destinations, and split coordinated disappearances. Score events over the stored frames (target: 70% full event, 30% leading action phrase). At each target timestamp, find strongest eligible anchor support **within that video** at least one second earlier/later, using prefix/suffix maxima. Require target and anchors ≥ 0.185314 (prior facet floor), target within 0.065502 of its peak, anchors within 0.035 of their peaks; gone/appears/again also requires a score change ≥ 0.020. Rank eligible targets by 80% target + 20% mean anchor score; otherwise NOT_FOUND. Return the target timestamp. This verifies order of similarity peaks, not person identity or optical motion. Parameters are generic, no query IDs or labeled timestamps enter search.

### Temporal evidence (manual review, not official accuracy)

| Query | Frozen Stage 3 | Stage 4 target; selected anchors | Review |
|---|---|---|---|
| Q05 | V2 16.5s | V2 49s; bus 17.5s, bicycle 30.5s | Recovered pedestrian after both have gone. |
| Q21 | V2 49s | V2 49s (single-frame) | Dark pedestrian left of red SUV, retained. |
| Q22 | NOT_FOUND | V2 16.5s; cyclist 30.5s | Correct order and bus, incomplete front-of relation. |
| Q23 | V4 51s | V4 53.5s; bend 34s | Upright customer with shoulder bag, ordered support. |
| Q24 | V3 56s | V3 56s; light-blue person 35s | Plausible target near drinks; anchor incorrectly localized. |

**Two timestamped failure analyses.** Q22: at V2 16.5s the bus is still to the left of the orange lift; at 19.5s it visibly overlaps the lift. V2 30.5s contains the cyclist, so ordering is valid but spatial grounding is incomplete. Q24: selected anchor V3 35s shows the blue-clothed person on the floor away from the drinks station; manually inspected V3 46s shows that person at the table. The dark-clothed target V3 56s is near the drinks and follows the true arrival, but the system's anchor is not proof of arrival. The selected and reference frames are in [failure_evidence.jpg](failure_evidence.jpg). [Ordered target/anchor evidence](temporal_evidence.jpg), [previous/final comparison](changed_queries_comparison.jpg).

All 20 non-temporal outputs are identical, including the prior four absent-query rejections and unresolved small-object/action misses. In particular Q08/Q17 still return incorrect scenes and Q10–Q12 still incorrectly abstain. No claim of generalization to unseen clips.

## Measured bottleneck improvement

Repeated text-model inference dominates latency. Cache exact text embedding batches per encoder (LRU, cap 256 entries/8 MiB embedding bytes). Never cache results, similarities, timestamps or image data; recompute ranking, rejection and order on each request. Unseen texts are encoded normally. All modes used the same CPU (AMD EPYC 9V74, six Torch threads, OpenBLAS one thread), same index and 24-query list. Three complete measured passes (72 query latencies/mode) followed one complete full-list warm-up; each mode ran sequentially in a fresh process. Cold start includes loading cached model weights, index validation, internal warm-up and first result. Full-list warm-up begins with cleared text cache. No GPU. Per-query warm timings include text encoding/cache lookup, scans, verification and ordering, exclude startup, index/file I/O and visualization.

Index: **480 full frames + 1,440 crops (240 distinct crop-sampled frames)**, **424.1665s build** (164.4496s global + 259.7169s crops; excludes model loading); **3,963,317 data bytes** (3,965,085 including metric JSONs). Fresh model download/setup took 109.08s separately; no index speedup claimed.

| Mode | Cold start (s) | Warm median (ms) | Warm p95 (ms) |
|---|---:|---:|---:|
| Frozen Stage 3, uncached | 7.5361 | 311.179 | 908.827 |
| Same Stage 4 logic, uncached | 10.0782 | 145.862 | 522.739 |
| Final Stage 4, cached | 6.4511 | 1.066 | 1.500 |

Cache-only median speedup ≈ **137×**, p95 ≈ **348×** on the repeated exact list. 132 hits, 45 misses (warm-up), 0 evictions, 522,240 vector bytes; all cached/uncached final answers byte-identical. No first-time/unique-query or cold-start speedup claim. Shared CPU variability is visible in uncached pass latencies. [Previous](previous_measurements.json), [uncached](uncached_measurements.json), [cached](final_measurements.json) contain individual samples, cold/warm-up and pass statistics. [Fresh build](fresh_regional_index_metrics.json), [environment](run_environment.json).

## Verification and decision

AI-assisted suggestion **accepted:** cache text batches but not final results, because identical cached and uncached answers and actual repeated timings show a quality-preserving improvement. **Rejected:** a same-crop action/location co-occurrence score, evaluated on development temporal queries, did not change Q22/Q24's incorrect/ambiguous target or anchor times ([experiment](colocation_experiment.json)); extra compute without evidence benefit. The suite passes **23 tests**, including strict within-video ordering, multiple anchors, new queries, exact rejection schema, cache mutation/eviction and cached/uncached parity. Actual three-mode search ran with footage hidden and downloads disabled. See [agent log](../../AGENT_LOG.md). Original videos, model weights, indexes and secrets excluded; commands/dependencies in [README](../../README.md).
