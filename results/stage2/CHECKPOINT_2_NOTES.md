# Checkpoint 2 — search for details

## Controlled experiment

The original unmodified checkpoint-1 implementation was run on all four supplied videos before any regional code was written. Its global embeddings and metadata were retained byte-for-byte for the regional pass. The combined query list contains all 13 questions. The initial observation, hypothesis and fixed first experiment are recorded in [PRE_EXPERIMENT.md](PRE_EXPERIMENT.md).

### Initial experiment and subsequent decision

The initial 0.65 raw-query crop fusion increased local evidence but **did not fix Q11**. The top result remained a V1 pedestrian; Q04 regressed from a correct pink bench in V1 to a gym distractor in V3. This is evidence that maximizing local similarity can reward unrelated visually salient objects while losing global context. See [initial answers](region_only_answers.json) and [metrics](region_only_search_metrics.json).

Exploratory query-caption and attribute-facet ablations are retained in [prompt results](exploratory_prompt_ablation.json) and [facet results](exploratory_facet_ablation.json). For Q11, averaging attribute facets still ranked a V1 distractor at 5 s (0.256048) over the best V4 candidate at 34 s (0.237931). The requested bend near the bag is visible in V4 around 28–34 s. Thus the original failure remains even after adding better local resolution. CLIP patch resolution, compositional binding of several attributes to the same person, and the small size/short duration of the action all remain limitations.

A separate motion-guided crop experiment added 480 image vectors, 193.73 s of measured indexing work and 1,027,539 bytes. It did not solve Q11, and Q13 moved back to a seated frame at 8 s rather than the standing-up transition. It was not adopted; [answers](exploratory_motion_answers.json) and [cost](exploratory_motion_metrics.json) are saved.

The submitted configuration uses the same uniform grid index; a conservative 0.35 weight and a normalized ensemble of the original query and an instruction-stripped descriptive text. This restored Q04, kept all previously clear object matches and brought Q13 closer to the event. The region-weight stored in the historical index measurement (0.65) reflects the initial experiment, whereas the submitted search explicitly uses 0.35 via the default ensemble path. No per-query settings, target timestamps or answer overrides are used. These are development-set choices, without a held-out set; they do not establish generalization.

## Visual comparison

The following labels are a manual qualitative review of actual top-1 selected frames, not official ground truth or a benchmark score. A clear match shows the requested evidence, a plausible match has an ambiguous relation or action, and a miss lacks an essential requested detail. Both systems returned FOUND for every query regardless of actual correctness.

- [Q01–Q05 paired evidence](comparison_01-05.jpg)
- [Q06–Q10 paired evidence](comparison_06-10.jpg)
- [Q11–Q13 paired evidence](comparison_11-13.jpg)

| Query | Frozen baseline (video, time, cosine) | Selected regional ensemble (video, time, fused score) | Manual review | Reason |
|---|---|---|---|---|
| Q01 | V4, 49.0s, 0.283892 | V4, 49.0s, 0.281336 | Miss → miss | Hallway benches/chairs distract from V1 waiting area. |
| Q02 | V2, 17.5s, 0.320535 | V2, 17.5s, 0.341918 | Clear → clear | White bus in foreground (same frame). |
| Q03 | V2, 30.5s, 0.283474 | V2, 31.0s, 0.291533 | Plausible → plausible | Cyclist beside parked cars; exact between-cars relation ambiguous. |
| Q04 | V1, 27.0s, 0.252546 | V1, 23.0s, 0.232381 | Clear → clear | Person on pink bench retained; raw regional run chose gym. |
| Q05 | V2, 17.5s, 0.238538 | V2, 17.5s, 0.252252 | Miss → miss | Bus still present; ordering/absence not modeled. |
| Q06 | V1, 3.5s, 0.190681 | V1, 3.0s, 0.215713 | Clear → clear | Camouflage backpack on dark bench; local crop strengthens detail. |
| Q07 | V2, 30.0s, 0.230535 | V2, 30.0s, 0.250781 | Clear → clear | Small red hydrant near grass; same selected timestamp. |
| Q08 | V3, 55.5s, 0.254112 | V3, 20.0s, 0.261113 | Clear → clear | Silver dispensers near bleachers in both frames. |
| Q09 | V4, 4.5s, 0.265715 | V4, 14.0s, 0.272293 | Clear → clear | Orange packets visible; new timestamp still matches. |
| Q10 | V3, 40.5s, 0.319240 | V3, 35.0s, 0.325844 | Miss → miss | Red top appears among/behind chairs rather than left of entire block. |
| Q11 | V1, 1.5s, 0.247220 | V1, 5.0s, 0.255805 | Miss → miss | Walking pedestrian in V1, not bending over bag in V4. |
| Q12 | V3, 54.5s, 0.294654 | V3, 38.0s, 0.291272 | Miss → miss | Light-blue person in gym; neither selected instant shows reaching for drinks. |
| Q13 | V4, 43.5s, 0.283129 | V4, 10.0s, 0.289159 | Miss → plausible | New frame at 10 s is near the standing-up transition (roughly 9–10 s); exact action requires adjacent frames. |

**Assessment:** six clear matches in both runs; one plausible match in the baseline and two in the selected run. Misses changed from six to five on this subjective review. The hypothesized Q11 improvement did not occur. These categories do not imply accuracy under an external evaluator. Scores refer to different text/visual representations and are not calibrated confidence values.

### Earlier queries and regression

Compared with the two-video checkpoint-1 run, adding new videos introduced a Q01 hallway distractor already in the frozen four-video baseline. The selected ensemble does not fix that issue. Q02 remains correct, Q03 remains plausible, Q04's initial regional regression was restored, and Q05 remains a temporal/negation failure. We do not claim a universal improvement from crops. Q06–Q09 are clear small-object matches even before the change; changing timestamps or raising similarity alone is not an accuracy improvement.

## Indexing and search cost

| Measured quantity | Frozen four-video baseline | Selected regional system |
|---|---:|---:|
| Global frames, 512-D | 480 | 480 |
| Additional crop embeddings, 512-D | 0 | 1,440 |
| Indexing time, model startup excluded | 172.37 s | 484.55 s (172.37 + 312.18) |
| Data index bytes (arrays and metadata) | 1,011,235 | 3,963,317 |
| Median warm query latency | 163.55 ms | 416.11 ms |
| Mean warm query latency | 223.22 ms | 530.35 ms |

The combined time is the sum of separately measured global and regional passes, excluding startup and reuse/copy overhead. It is not a single end-to-end wall-clock benchmark. Approximately 2.81× indexing time, 3.92× storage, 2.54× median warm latency. The initial raw-query regional median was 232.61 ms; the extra text encoding for the final ensemble adds cost. Exact cosine scans scale with the number of stored vectors, and crop embedding generation dominates indexing. Measurements were on shared CPU resources with six requested model threads; timing can vary and does not predict GPU latency. Motion-experiment storage/time is excluded from the selected system.

Machine-readable [baseline index](baseline_index_metrics.json), [baseline search](baseline_search_metrics.json), [regional index](improved_index_metrics.json) and [selected search](improved_search_metrics.json) reports contain measurement scopes. [Environment record](run_environment.json). Original footage was temporarily unavailable during the final independent search, confirming that search needs only the stored index/model rather than re-reading source videos.

## Automated regression check

The small-object synthetic test sets up two frames: the whole-frame ranking favors a distractor, but a correctly aligned crop of the genuine target ranks above it after fusion. This tests crop boosting and correct frame alignment rather than asserting that CLIP recognizes real backpacks or body attributes. The suite also tests grid coverage, fresh and reused index persistence, score normalization and caption preservation: **10 passed**. Real-video evidence review is separate from the synthetic engineering tests.

## What remains

Better compositional grounding could use a detector with attribute-aware person/bag regions or a stronger vision encoder; action-specific verification needs short temporal windows rather than single frames. A rejection strategy and true event-order reasoning are intentionally not introduced in this checkpoint. No model weights, generated indexes, source videos or secret material are shipped. Contact sheets contain only the requested evidence frames, with the dataset attribution alongside them.
