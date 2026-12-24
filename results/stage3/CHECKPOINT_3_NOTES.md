# Checkpoint 3 — when to return nothing

## Frozen baseline and research

Before changing the retrieval code, the program from the checkpoint-2 submission was run unchanged on the existing four-video regional index and the combined 20 queries. The original interface and index schema remain unchanged. [Frozen answers](previous_answers.json) and [timings](previous_search_metrics.json) are retained. The previous system returns the globally highest fused score whether or not the query is supported. The missing cyclist in a gym (Q14) has similarity 0.303574 and the wrong-color yellow school bus (Q16) has similarity 0.299013. In contrast the actually visible camouflage backpack (Q06) has score 0.215713. A single minimum cosine threshold cannot separate these cases without losing genuine matches.

Research motivation (not a claim of reproducing those methods): Ming et al. (NeurIPS 2022) investigate open-set recognition using alignment between text concepts and visual features ([paper](https://proceedings.nips.cc/paper_files/paper/2022/hash/e43a33994a28f746dcfd53eb51ed3c2d-Abstract-Conference.html)). Here the object is to abstain from retrieval when none of the indexed frames supplies sufficient evidence, not to classify images into a fixed in-distribution taxonomy. Yuksekgonul et al. (ICLR 2023) examine weaknesses in visual-language models' understanding of attributes, relations and order ([paper](https://arxiv.org/abs/2210.01936)); this motivates explicit facet and attribute checks. Our rule is a lightweight CLIP heuristic and cannot guarantee that two detected attributes belong to the same object. CLIP itself is described by Radford et al. (2021) ([paper](https://proceedings.mlr.press/v139/radford21a.html)).

## Rejection method

Use the unchanged Stage 2 full-query ranking scores S. Split the instruction-stripped description into shallow phrases at common relational/prepositional boundaries. For each facet, compute cosine similarity with every global frame and its same-timestamp local crops using the same 0.35 fusion. Let F_j(t) be the fused score of facet j at time t. The highest score across this corpus is M_j=max_t F_j(t). For a phrase with exactly one unambiguous explicitly named color, generate otherwise identical alternative-color phrases from a fixed general color vocabulary. Compare the alternatives on the same timestamp. Skip color disjunctions and phrases with no or multiple color terms. No detected boxes or ground-truth text is used.

A candidate frame must satisfy **all** the following gates (inclusive boundaries):

| Feature | Fitted threshold | Meaning |
|---|---:|---|
| S(t) | >= 0.210713 | Minimum full-query similarity |
| max(S) − S(t) | <= 0.018620 | Stay close to the original ranker |
| min_j F_j(t) | >= 0.185314 | Every parsed facet has minimum evidence |
| max_j (M_j − F_j(t)) | <= 0.065502 | Avoid a frame that lacks one required facet relative to other frames |
| M_0 − F_0(t) | <= 0.030727 | Stronger consistency of leading subject/action phrase |
| max(0, alternative-color score − requested-color score) | <= 0.014260 | Screen for strong color contradictions; zero if no applicable color |

The last feature is maximized over all color-eligible facets and alternate colors. The candidate set contains all 480 indexed frames, and the highest original full-query fused score among eligible candidates wins. If no candidate passes, output exactly {"id": ..., "status": "NOT_FOUND"}. Otherwise preserve the original FOUND fields and score. Decision thresholds are fixed, not query-id specific. No labels/timestamps are loaded by the production search. The scores are heuristics on this encoder/index, not probabilities or guarantees of absence.

## Calibration protocol

[Split](split.json) chosen before inspecting new-query outcomes outside the calibration subset: Q02, Q04, Q06, Q07, Q14, Q15, Q16; five present, two absent. Earlier examples were previously seen during development of Stage 1/2. The remaining 13 are held out from Stage 3 threshold selection only, not a completely independent unseen corpus. Q15 is the small sign with low visual signal: the previous system selected V4 50s, but its manual calibration anchor V1 20s clearly contains the sign. [Calibration labels and anchors](calibration_labels.json) are independent of the search implementation.

For lower-bound gates, choose the minimum observed positive-anchor feature minus 0.005; for upper-bound gates, choose the maximum plus 0.005. This tolerance was fixed before the calibration measurement. It ensures that all five visually confirmed anchors are eligible. Initial five-gate calibration retained the positives, recovered Q15 (V1 49s), rejected Q16, but did not reject Q14. The Q14 full-query score remained high while its leading cyclist facet gave a weak match. A separate leading-facet relative gap was then added and calibrated by the same positive-envelope rule, using only these seven queries. The largest positive primary gap was 0.025727 (sign anchor), plus slack 0.005. Q14's original gym frame had a gap of 0.048649. Under the new gate no frame survived for Q14. For Q16, the alternate-color conflict at the original white-bus frame was 0.028824, exceeding the positive-calibrated 0.014260 gate. The color gate also discarded Q15's wrong scene (0.022380) and recovered the actual sign. The [initial configuration](initial_config.json), [initial report](initial_calibration_report.json) and [final calibration report](calibration_report.json) are saved. The selected config and code were hashed before evaluating the held-out queries ([hashes](frozen_rejection_hashes.txt)). No threshold tuning followed the final held-out run.

**Simpler ablation:** on the frozen scores alone, the calibrated minimum S>=0.210713 would reject only Q20, one of four manually absent queries (zero real-query status rejections). In particular it accepts the high-scoring wrong gym cyclist, wrong bus color and helmet. The full rule rejects the four manually absent queries but has a measurable cost to recall.

## All-20 visible evidence comparison

Labels are manual observations, not official ground truth. 'Clear' means visible requested evidence; 'plausible' means an ambiguous spatial/action relation; 'miss' lacks a key requirement. A present query with an incorrect returned frame is a retrieval failure even if its output status is FOUND. Absence is assessed from the supplied sequences and scene reviews, not inferred from the model score. Q19's reference exchange around V4 8s is somewhat ambiguous; it is conservatively counted as present, and the selected V4 56s frame does not clearly show the reach. Reference timestamps are for assessment only, not returned answers or search rules.

Paired top-1 evidence sheets: [01–05](comparison_01-05.jpg), [06–10](comparison_06-10.jpg), [11–15](comparison_11-15.jpg), [16–20](comparison_16-20.jpg). The [manual reference sheet](manual_reference_evidence.jpg) shows examples of real queries the system misses/rejects. The source footage remains outside the repo; only requested evidence frames are included with attribution. The manual [evaluation labels](evaluation_labels.json) and [summary](evaluation_summary.json) can be recomputed with the evaluation script.

| ID | Split | Present? | Frozen Stage 2 | Verified Stage 3 | Visible assessment |
|---|---|---|---|---|---|
| Q01 | Held out | Yes | V4 49.0s (0.281336) | V4 49.0s (0.281336) | miss → miss: Both return the locker hallway rather than the waiting room. |
| Q02 | Cal | Yes | V2 17.5s (0.341918) | V2 17.5s (0.341918) | clear → clear: White bus in the foreground; unchanged. |
| Q03 | Held out | Yes | V2 31.0s (0.291533) | V2 31.0s (0.291533) | plausible → plausible: Cyclist near parked cars; exact between-cars relation ambiguous. |
| Q04 | Cal | Yes | V1 23.0s (0.232381) | V1 23.0s (0.232381) | clear → clear: Seated person near pink bench and window; unchanged. |
| Q05 | Held out | Yes | V2 17.5s (0.252252) | V2 16.5s (0.248202) | miss → miss: Both select earlier frames while the bus is visible; no order reasoning. |
| Q06 | Cal | Yes | V1 3.0s (0.215713) | V1 3.0s (0.215713) | clear → clear: Camouflage backpack on black bench; unchanged. |
| Q07 | Cal | Yes | V2 30.0s (0.250781) | V2 30.0s (0.250781) | clear → clear: Small red hydrant on grass; unchanged. |
| Q08 | Held out | Yes | V3 20.0s (0.261113) | V4 56.0s (0.250059) | clear → miss: Previously correct silver dispensers in gym; verification picks V4 snack table instead. |
| Q09 | Held out | Yes | V4 14.0s (0.272293) | V4 14.0s (0.272293) | clear → clear: Orange snack packets on table near lockers; unchanged. |
| Q10 | Held out | Yes | V3 35.0s (0.325844) | NOT_FOUND | miss → rejected_present: Prior frame lacks exact left-of relation; final system falsely rejects genuinely present scene. |
| Q11 | Held out | Yes | V1 5.0s (0.255805) | NOT_FOUND | miss → rejected_present: Prior frame is walking pedestrian in V1. Final abstention is better than the wrong evidence but misses real event. |
| Q12 | Held out | Yes | V3 38.0s (0.291272) | NOT_FOUND | miss → rejected_present: Prior frame is person approaching the table, not reaching. Final rejects the genuine event. |
| Q13 | Held out | Yes | V4 10.0s (0.289159) | V4 10.0s (0.289159) | plausible → plausible: Both choose 10s, near the transition; surrounding frames are needed for exact action. |
| Q14 | Cal | No | V3 50.5s (0.303574) | NOT_FOUND | miss → rejected_absent: High scene score without cyclist; leading-facet gap rejects. |
| Q15 | Cal | Yes | V4 50.0s (0.264243) | V1 49.0s (0.255077) | miss → clear: Prior hallway distractor conflicts on black pole; valid waiting-room candidate passes instead. |
| Q16 | Cal | No | V2 15.5s (0.299013) | NOT_FOUND | miss → rejected_absent: Counterfactual color score is higher than requested yellow; all candidates fail. |
| Q17 | Held out | Yes | V1 27.0s (0.217348) | V4 33.5s (0.214714) | clear → miss: True small object rejected by facet/primary gaps; wrong V4 hallway fallback passes. |
| Q18 | Held out | No | V4 55.5s (0.289492) | NOT_FOUND | miss → rejected_absent: Prior retrieves people near snack table without helmet; color conflict and other gates reject. |
| Q19 | Held out | Yes | V4 56.0s (0.250058) | V4 56.0s (0.250058) | miss → miss: Both choose 56s: correct snack table and customer, but no clear customer reach/exchange at the selected instant. Presence label is a manual plausible judgment. |
| Q20 | Held out | No | V1 10.0s (0.204557) | NOT_FOUND | miss → rejected_absent: The baseline selects waiting room without bicycle; multiple gates reject. |

## Quantitative summary by split

| Metric | Calibration (7), frozen → verified | Held out (13), frozen → verified | All (20), frozen → verified |
|---|---:|---:|---:|
| Absent correctly rejected | 0/2 → 2/2 | 0/2 → 2/2 | 0/4 → 4/4 |
| Absent wrongly FOUND | 2 → 0 | 2 → 0 | 4 → 0 |
| Present returned FOUND (not necessarily correct) | 5/5 → 5/5 | 11/11 → 8/11 | 16/16 → 13/16 |
| Present incorrectly NOT_FOUND | 0 → 0 | 0 → 3 | 0 → 3 |
| Clear positive retrieval | 4 → 5 | 3 → 1 | 7 → 6 |
| Plausible positive retrieval | 0 → 0 | 2 → 2 | 2 → 2 |
| Returned wrong evidence for present query | 1 → 0 | 6 → 5 | 7 → 5 |

The four absent-query false matches were correctly rejected: two on calibration (Q14, Q16) and two held out (Q18, Q20). However, the system falsely rejects three present queries (Q10–Q12), all already wrong in the previous system. Do not count those abstentions as successful absence detections. It also loses two previously clear frame matches (Q08 and Q17), because the true small-object candidate fails the facet/primary checks and a wrong-scene fallback passes. It recovers one clear positive (Q15, calibration). Thus even though negative-query rejection improves, held-out clear-match retrieval decreases; equal-weight strict clear-match-or-correct-abstention success is 3 of 13 in both systems. If plausible matches are separately allowed, 5 of 13 in both. This is a small development corpus with uncertain labels, so no generalization or official accuracy is claimed. Tight relative gaps can punish small/dim objects whose facets score better in distractor scenes. Scene compositionality and actual temporal reasoning remain open problems. A future investigation could use localized detector verification, per-facet calibration on a larger diverse held-out set, or temporal windows. Do not optimize the thresholds further on these held-out cases.

## Performance

| Quantity | Frozen Stage 2 | Verified Stage 3 |
|---|---:|---:|
| Global embeddings | 480 | 480 |
| Crop embeddings | 1,440 | 1,440 |
| Stored index bytes | 3,963,317 | 3,963,317 |
| Median warm-query latency | 378.187 ms | 836.379 ms |
| Mean warm-query latency | 488.451 ms | 813.727 ms |

Both runs used the same persisted index, pinned CLIP, CPU and six requested threads, and all 20 queries. No re-indexing or extra image embeddings are needed. The runtime cost is about 2.21× median and 1.67× mean, due to facet/alternate-color encodings and extra matrix products. Model startup, warmup, index/file I/O and visualization excluded. CPU scheduling introduces variability. [Previous timings](previous_search_metrics.json), [verified timings and diagnostics](verified_search_metrics.json). Real search completed with original video directory temporarily hidden and model networking disabled. Test suite: 16 passed, including a true FOUND and exact NOT_FOUND schema from persisted synthetic index, no-candidate, higher-scoring distractor rejection, color-ambiguity handling and scalar/batched parity.

Reproduce the summary (labels are assessment-only):
```bash
python -m experiments.evaluate_rejection --before results/stage3/previous_answers.json --after results/stage3/verified_answers.json --labels results/stage3/evaluation_labels.json --split results/stage3/split.json --config rejection_config.json --out results/stage3/evaluation_summary.json
```
