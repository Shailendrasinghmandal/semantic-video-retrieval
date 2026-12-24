# Semantic video retrieval — AI2SEE

A zero-shot, reusable video frame search engine. Checkpoint 1 used full-frame CLIP. Checkpoint 2 adds overlapping regional views for retrieval of small objects and localized interactions. Checkpoint 3 adds calibrated open-set evidence verification and a NOT_FOUND result. Checkpoint 4 adds explicit within-clip before/after retrieval and a bounded process-local text embedding cache. All videos are searched together; no model training, hardcoded answers, dataset-specific regions, video hashes, source annotations or reindexing at query time. Calibration labels are used only to derive fixed scalar thresholds, not in production search.

- **Stage 1:** [notes](results/CHECKPOINT_1_NOTES.md), [original queries](results/stage1_queries.json), [original answers](results/stage1_answers.json), [contact sheet](results/contact_sheet.jpg).
- **Stage 2:** [pre-experiment hypothesis](results/stage2/PRE_EXPERIMENT.md), [baseline answers](results/stage2/baseline_answers.json), [regional answers](results/stage2/improved_answers.json), [comparison and evaluation](results/stage2/CHECKPOINT_2_NOTES.md).
- **Stage 3:** [calibration and evaluation](results/stage3/CHECKPOINT_3_NOTES.md), [frozen previous answers](results/stage3/previous_answers.json), [verified answers](results/stage3/verified_answers.json), [split](results/stage3/split.json), [fixed thresholds](rejection_config.json).
- **Stage 4:** [short final report](results/stage4/REPORT.md), [all 24 answers](answers.json), [previous system](results/stage4/previous_answers.json), [final measured search](results/stage4/final_measurements.json), [temporal evidence](results/stage4/temporal_evidence.jpg).
- [Changelog](CHANGELOG.md), [agent verification log](AGENT_LOG.md), [dataset attribution](CREDIT.txt).

## Method

The global baseline remains unchanged:

1. Decode sequentially with PyAV, preserving actual presentation timestamps relative to each clip start.
2. Sample at **2 FPS**, choosing the first decoded frame at or after each sampling grid point. Fast events can still be missed.
3. Letterbox the complete frame to 224×224 pixels instead of removing the edges by center-cropping.
4. Use pretrained **CLIP ViT-B/32** (`openai/clip-vit-base-patch32`, revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`), and L2-normalize all 512-dimensional float32 image/text vectors.
5. Store global frame metadata and embeddings. Compute exact cosine similarities for each query; deterministic top-1 selection.

### Stage 2: regional indexing and fusion

- For every second globally sampled frame (approximately 1 FPS by default), generate six overlapping rectangular crops with a uniform 3×2 grid. Each covers 44% of frame width and 66% of frame height. This covers every pixel while increasing the effective size of localized objects.
- Encode each crop with the **same** CLIP encoder and preprocessing as the baseline. Persist crop embeddings and their exact global frame row indices. No coordinates are chosen from manual labels or specific videos.
- The selected configuration averages the normalized original query embedding with a normalized descriptive caption embedding (only a leading instruction such as “Find” or “Show” is removed), then L2-normalizes that average. Let `G` be full-frame cosine, `L` the best crop cosine for the same timestamp, and `w = 0.35`. The score is `G + w * max(0, L - G)`. A frame without regional embeddings has score `G`. There is no transfer of crop evidence between times. The initial raw-query regional experiment used `w=0.65` and is retained for comparison; it regressed a prior query.
- The fused score remains in [-1, 1] but **is not a calibrated probability** or the original raw cosine. A high local score can improve a frame's rank; global context is retained to reduce the risk of isolated distractors. Stage 2 mode always returns one FOUND per query. Stage 3 mode adds rejection. Stage 4 supports a small before/after grammar and state-change tests; arbitrary negation, identity tracking and temporal reasoning remain unresolved.
- Two-pass design: first global indexing, then an aligned regional pass. Reusing a known same-input baseline is optional for controlled experiments. Default indexing builds both from scratch.

### Stage 3: calibrated evidence verification

The same stored global and regional embeddings are reused. The complete-query fused score still ranks candidate frames. Shallow syntactic facets isolate requested objects, appearance and context. For each frame, compute the weakest facet cosine, the largest per-facet reduction relative to that facet's best score anywhere in the index, and the reduction for the leading (primary entity/action) facet. If a facet contains a single explicit color, compare it with otherwise identical alternate-color descriptions; treat the largest alternate-over-requested score as contradiction evidence. This is a CLIP-based heuristic, not a color detector or a proof that all nouns refer to the same person.

Search returns the highest full-query score among all frames that pass **all** fixed gates in [rejection_config.json](rejection_config.json). If none pass, return only the query ID and NOT_FOUND. Thresholds were derived only from five visually confirmed calibration anchor frames with 0.005 slack, then an extra leading-facet check was assessed on the same calibration set. The other thirteen queries were evaluated after freezing the rule. See [checkpoint notes](results/stage3/CHECKPOINT_3_NOTES.md) for failures, false rejection, evidence sheets and research references. No query IDs, manual labels, ground-truth timestamps or clip-specific rules enter the retrieval path. Thresholds are model/corpus dependent; they require recalibration if the index distribution or scoring system changes.

### Stage 4: ordered event retrieval and repeated-search optimization

The query parser separates a target from earlier/later anchors for common prefix/suffix **before**, **after**, **then** and **followed by** forms. It resolves simple destination "there" references and splits coordinated objects in explicit disappearance clauses. Encode each event description with CLIP; the target score is 70% full target phrase and 30% leading entity/action phrase. For every target frame, find the best anchor at least 1 second earlier/later **within the same video**, using prefix/suffix maxima over timestamps. Every anchor must pass minimum evidence and relative drop limits. Explicit gone/appears/again cases also require a 0.020 score decline at the target relative to the anchor. The selected result maximizes 0.8 target score + 0.2 mean anchor support among eligible targets. NOT_FOUND if no frame qualifies. The output timestamp is the **target**, not its anchor. This is score-based order verification, not object tracking or guaranteed event detection. Non-temporal queries use the unchanged Stage 3 score gates.

Repeated text inference is the optimization target: a process-local, bounded LRU stores exact text-batch embeddings (256 entries and 8 MiB vector-byte cap; not answers or image scores). Text cache keys contain exact batch strings and order, bound to the same encoder instance. A miss runs the normal CLIP model, and every query independently recomputes similarities, gates, temporal matching and result assembly. The cache is empty on program start; use `--no-text-cache` to disable it. It is not persisted in the index and cannot speed a unique first query. Query IDs and manual timestamps are never used to determine relevance.

## Setup

Python 3.10–3.12; tested with Python 3.12. From repository root:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell instead:
# .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For a CPU-only PyTorch install, optionally run this before installing requirements:
```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
```

A CUDA-capable device is used automatically if a compatible PyTorch build is installed. Override with `--device cpu` or `--device cuda`. First invocation downloads the pinned model (roughly 600 MB); weights are never committed.

## Reproduce the final checkpoint 4

Extract the supplied video clips from both packages into the local ignored directory:

```text
videos/
  V1.mp4
  V2.mp4
  V3.mp4
  V4.mp4
```

The root `queries.json` contains all 24 public queries in original order (matches the supplied all_public.json). The required two commands are unchanged; default indexing builds the regional index and default search uses Stage 4 temporal verification and text cache:

```bash
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

Use arbitrary input paths, names and query JSON as in Stage 1. No need to store source videos for search: only the index and official model are used.

### Benchmark Stage 4

For the actual experiment all modes use CPU, six Torch threads, OpenBLAS one thread, identical fresh index, pinned pretrained CLIP, 224×224 letterboxed images, 2 FPS full / 1 FPS regional. In Linux/macOS set:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6
python main.py index --videos videos --out index --device cpu --threads 6
python -m experiments.benchmark_repeated --index index --queries queries.json --mode previous --out results/stage4/previous_measurements.json --answers results/stage4/previous_answers.json
python -m experiments.benchmark_repeated --index index --queries queries.json --mode temporal-uncached --out results/stage4/uncached_measurements.json --answers results/stage4/uncached_answers.json
python -m experiments.benchmark_repeated --index index --queries queries.json --mode temporal-cached --out results/stage4/final_measurements.json --answers answers.json
python -m experiments.temporal_evidence --videos videos --metrics results/stage4/final_measurements.json --out results/stage4/temporal_evidence.jpg
```

On Windows PowerShell use `$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="6"` instead of export. The benchmark performs one complete warm-up and three full measured passes per mode in separate processes. The first-query cold probe is separately measured and its cache cleared before warm-up. Individual latencies, median and p95, timings and cache statistics are recorded. The benchmark checks repeated answers exactly. The earlier non-rejecting and verified modes remain callable for ablations. No original videos or weights are in the repository; first execution downloads the pinned model if it is missing.

### Reproduce Stage 3 and the calibration

Use a regional index built as above. The original Stage 2 ranker is retained as an explicit mode:

```bash
python main.py search --index index --queries results/stage3/queries.json --out results/stage3/previous_answers.json --metrics results/stage3/previous_search_metrics.json --mode regional --device cpu --threads 6
python -m experiments.calibrate_rejection --index index --queries results/stage3/queries.json --labels results/stage3/calibration_labels.json --out results/stage3/calibration_report.json --config rejection_config.json --device cpu --threads 6
python main.py search --index index --queries results/stage3/queries.json --out results/stage3/verified_answers.json --metrics results/stage3/verified_search_metrics.json --mode verified --device cpu --threads 6
python -m experiments.compare_evidence --videos videos --queries results/stage3/queries.json --before results/stage3/previous_answers.json --after results/stage3/verified_answers.json --out results/stage3 --before-label "FROZEN STAGE 2" --after-label "VERIFIED STAGE 3"
```

Calibration is optional for reproduction: the delivered config contains the actual measured thresholds. It should not be fitted on the held-out queries. Use `--rejection-config path.json` to supply a separately calibrated configuration. `--mode regional` gives the exact prior non-rejecting ranker and allows the old fusion/prompt ablations. Verified mode requires the ensemble and weight 0.35; use `--mode verified` explicitly to reproduce Stage 3. A global-only index is searched using the unverified Stage 1 mode.

### Reproduce the Stage 2 frozen baseline and controlled comparison

The frozen Stage 1 implementation was run before modifying the code. The current baseline mode still invokes the same original functions.

```bash
python main.py index --videos videos --out index_baseline --mode baseline --device cpu --threads 6
python main.py search --index index_baseline --queries results/stage2/queries.json --out results/stage2/baseline_answers.json --metrics results/stage2/baseline_search_metrics.json --mode baseline --device cpu --threads 6
python main.py index --videos videos --out index_regional --base-index index_baseline --device cpu --threads 6
python main.py search --index index_regional --queries results/stage2/queries.json --out results/stage2/improved_answers.json --metrics results/stage2/improved_search_metrics.json --mode regional --device cpu --threads 6
```

`--base-index` is an explicit reuse option **only for the same unchanged video files and sampling rate**, not for unrelated input footage. It validates encoder identity, IDs and timestamps while re-indexing crops; it cannot prove image contents are unchanged. The default invocation always creates its own global index.

Generate side-by-side evidence (same selected top-1 timestamps; only visualization reads videos):
```bash
python -m experiments.compare_evidence --videos videos --queries results/stage2/queries.json --before results/stage2/baseline_answers.json --after results/stage2/improved_answers.json --out results/stage2
```

Optional controls: `--fps 2`, `--batch-size 16`, `--region-stride 2`, `--region-batch-size 24` and `--region-weight 0.35` (search override for experimentation), and `--prompt-mode ensemble|raw`. Use `--mode baseline` to search any global index without its regional views. `--metrics` chooses a search report path. `index/index_metrics.json` and `index/regional_index_metrics.json` report global and regional index measurements.

### Optional diagnostic experiments

The initial raw-text regional run is reproducible without rebuilding any index:

```bash
python main.py search --index index_regional --queries results/stage2/queries.json --out results/stage2/region_only_answers.json --metrics results/stage2/region_only_search_metrics.json --mode regional --prompt-mode raw --region-weight 0.65 --device cpu --threads 6
```

Text and attribute ablations (not the production search path):

```bash
python -m experiments.prompt_ablation --index index_regional --queries results/stage2/queries.json --out results/stage2/exploratory_prompt_ablation.json --facet-out results/stage2/exploratory_facet_ablation.json --device cpu --threads 6
```

An optional motion-guided crop experiment added further compute and was not adopted. To reproduce it:

```bash
python -m pip install -r requirements-experiments.txt
python -m experiments.motion_crops --videos videos --index index_regional --out index_motion --queries results/stage2/queries.json --device cpu --threads 6
```

All diagnostic outputs are development-set observations, not independently validated accuracy. The same fixed search configuration is used for every query.

### Input/output

Input:
```json
[{"id":"example","text":"a red bus"}]
```

Output (fictional example):
```json
[{"id":"example","status":"FOUND","video_id":"clip-A","time_s":12.5,"score":0.285}]
```

For insufficient evidence:
```json
[{"id":"example","status":"NOT_FOUND"}]
```
Exactly one record in input order per valid query. Video IDs are filename stems. A non-temporal FOUND score is the original full-query fused ranking score; a temporal FOUND score combines target and ordered anchor support. Neither is a calibrated probability; rejected records have no fabricated timestamps or scores.

### Index artifacts

- `embeddings.npy`: full-frame N×512 float32 vectors.
- `metadata.json`: schema, model/preprocessing identifiers, sample rate and aligned frame IDs/timestamps.
- `region_embeddings.npy`: R×6×512 float32 crop vectors.
- `region_rows.npy`: R int64 indexes linking regional vectors back to exact frame rows.
- `regions.json`: regional configuration and dimensions.
- `index_metrics.json`, `regional_index_metrics.json`: measured performance (not included in reported data-index byte size).

The persisted index is validated on load (schema, encoder, shape, dtype, normalization, and region-frame alignment); NumPy loads arrays without pickle.

## Verification

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Twenty-three automated tests use a deterministic test-only encoder and generated synthetic videos. Tests cover exact timestamps, padding, ranking, small-target regional boosting versus global distractors, full crop coverage, correct frame alignment and unchanged global embedding reuse, independent persisted search, fresh regional indexing without reuse, and caption-ensemble normalization and description preservation. The additional Stage 3 tests cover rejecting a higher-scoring contradictory candidate, selecting a valid alternative, all-candidates-fail, color ambiguity, facet parsing, vectorized score equivalence and exact output schema from a persisted index with the footage hidden. Stage 4 adds tests for prefix/suffix parsing, strict order and disappearance, cross-video isolation, multi-anchor agreement, exact cache parity/eviction, and arbitrary new ordered queries against a persisted synthetic index. Real pretrained model results are evaluated separately on the supplied clips.

## Public submission

Commit runnable code, README, queries, answers, threshold configuration, calibration and evaluation labels, comparison contact sheets, measured metrics, notes, agent log, changelog, and dataset attribution. **Do not commit footage, pretrained model weights, local indexes, credentials, original ZIPs or private logs.** Keep the original Stage 1 Git checkpoint.

## References

- Radford et al. (2021), [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html).
- [OpenAI CLIP](https://github.com/openai/CLIP).
- [Hugging Face pretrained model and weights](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268). CLIP inference uses the Transformers implementation; no upstream source code has been copied.
- [PyAV](https://pyav.org/), [NumPy](https://numpy.org/), and [Pillow](https://python-pillow.org/).
- MEVA dataset: see [CREDIT.txt](CREDIT.txt) for source and CC BY 4.0 attribution.
