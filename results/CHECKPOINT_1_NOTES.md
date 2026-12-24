# Checkpoint 1 — results and failure analysis

## Baseline run

The original two supplied silent MP4s were processed using the unchanged pretrained CLIP baseline. Each clip was 60 seconds at 30 FPS and 1920×1080. The system sampled at 2 FPS, indexed 120 actual presentation timestamps per clip, and produced 240 unit-normalized, 512-dimensional float32 vectors.

| Measurement | Actual run |
|---|---:|
| Device | CPU (AMD EPYC 9V74, shared environment) |
| Sample rate | 2 FPS |
| Batch size | 16 |
| PyTorch CPU threads | 6 |
| Frames processed | 240 |
| Embedding matrix size | 491,520 bytes |
| On-disk index size (matrix file + metadata) | 505,835 bytes (~494 KiB) |
| Index build time | 105.5427 s |
| Mean warm search latency | 221.477 ms |
| Median warm search latency | 178.800 ms |

Index time includes sequential decoding of source frames, sampling, preprocessing, inference, and writing vectors and metadata. The first model load took 102 seconds (included model download) and is excluded from index timing. Search loaded only the persisted index and pretrained model; both source videos were temporarily renamed out of their original location during the real search invocation. After one unrelated warmup, the reported per-query latency includes text tokenization/encoding, exact similarity scan and output assembly. It excludes model loading, index loading, output file writes and evidence visualization. Timing is machine-specific; it is not claimed as a GPU benchmark.

Raw measurements: [index metrics](index_metrics.json), [search metrics](search_metrics.json), [environment](run_environment.json). Exact output: [stage1_answers.json](stage1_answers.json). All five answer frames are included in the [contact sheet](contact_sheet.jpg).

## Visual inspection

These are qualitative checks of the five supplied results, not official ground-truth labels or a score on unseen videos.

| Query | Clip/time | Cosine | Visible evidence |
|---|---|---:|---|
| Q01 | V1 / 59.5 s | 0.264308 | Waiting area and multiple rows of benches; clear match. |
| Q02 | V2 / 17.5 s | 0.320535 | Large white bus in the foreground parking lot; clear match. |
| Q03 | V2 / 30.5 s | 0.283474 | Cyclist visibly riding near parked cars in the lot; plausible match, although the exact “between” spatial phrase may favor another moment. |
| Q04 | V1 / 27.0 s | 0.252546 | Person seated on the pink bench near the window; clear match. |
| Q05 | V2 / 17.5 s | 0.238538 | Incorrect: the bus is still visible and the later leftward-walking pedestrian is not the retrieved subject. |

Three clear matches, one plausible match, and one clear failure on the supplied five queries. No independently annotated accuracy or generalization claim.

## Surprising result: Q05

The Q05 frame is exactly the same as the Q02 bus frame. The query mentions a bus and a bicycle as events that are **already gone**. A single-frame, whole-query cosine score carries no explicit event history or negation constraint, and the highly salient bus may dominate the similarity. Inspection of the source sequence shows a bus around 15–20 s, a cyclist around 30–35 s, and the later pedestrian around 50–55 s.

### Testable hypothesis and diagnostic

If the bus words are biasing the retrieval toward the earlier bus scene, a pedestrian-only query should retrieve a later pedestrian frame while a bus-only query should retrieve the earlier bus. We tested this on the unchanged index. This is a diagnostic only, not a replacement of the submitted baseline predictions.

| Diagnostic query | Highest-scoring frame | Cosine |
|---|---|---:|
| Original Q05 | V2 / 17.5 s | 0.238538 |
| A pedestrian walking across the foreground of a parking lot. | V2 / 52.0 s | 0.306136 |
| A large white bus passing through a parking lot. | V2 / 17.5 s | 0.348875 |

For the original query, even the manually inspected pedestrian frame at 50 s (0.201090) scores below the bus frame at 17.5 s (0.238538). The shift to 52 s for the pedestrian-only text supports the hypothesis that entity wording and missing temporal constraints matter; it does not prove that CLIP can reason about order or absence. The queries differ in wording, so their raw cosine values are not calibrated across queries.

Reproduce without reindexing:
```bash
python -m experiments.compare_queries --index index --texts experiments/q05_ablation.json --inspect V2:17.5 V2:35 V2:50 V2:55 --out results/q05_diagnostic.json --device cpu --threads 6
```

The recommended next experiment is to retrieve the target action and anchor events separately, then enforce their ordering within each clip, rather than simply stripping context words. For small objects, compare local crops with the full-frame baseline using fixed evaluation queries. Do not hardcode clip IDs or timestamps in the actual search method.

Decision for checkpoint 1: keep the baseline reproducible and report Q05 unchanged. Save temporal handling for the appropriate later checkpoint.
