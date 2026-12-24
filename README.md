# Semantic video retrieval — AI2SEE

Checkpoint 1: find a single frame across a collection using a natural-language query, with a reusable on-disk index. The baseline is zero-shot; no video-specific answers, file hashes, annotations, training or reindexing at query time.

## Method

1. Decode each video sequentially with PyAV (FFmpeg bindings), retaining its actual presentation timestamp relative to the clip start.
2. Sample at **2 frames/second**: at most one frame per 0.5-second grid interval, selecting the first decoded frame at or after each grid point. This balances latency/storage and short-action coverage; fast events can still be missed.
3. Resize the full image to fit 224×224 pixels, padding the remaining space with a near-mean RGB color. Unlike a center crop, this retains both edges of surveillance footage, at the cost of reducing the useful pixel area.
4. Use the pretrained **CLIP ViT-B/32** image encoder (Hugging Face model `openai/clip-vit-base-patch32`, revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`). The paired text encoder embeds each query as written. L2-normalize all embeddings.
5. Save the float32 N×512 matrix and aligned video IDs/timestamps. Search computes a matrix-vector inner product (cosine similarity) against every stored frame and returns the strongest frame. Ties use the first stable index row.

The ranking score is raw cosine similarity between unit image and text embeddings, in [-1, 1]; it is not a calibrated probability. Checkpoint 1 always returns one FOUND result per input query. It has no rejection threshold, object-specific crops or event-order constraints. These are intentionally deferred for subsequent checkpoints.

## Setup

Use Python 3.10–3.12; tested on Python 3.12. From repository root:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell instead:
# .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For a CPU-only PyTorch install (optional), use this before installing requirements:
```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
```

CUDA-capable devices are selected automatically if a compatible PyTorch build is installed; otherwise CPU is used. The first invocation downloads the pinned model weights from Hugging Face (roughly 600 MB, excluding dependencies). They are never checked into the repo.

## Reproduce checkpoint 1

Extract the assessment-supplied videos into a local, ignored `videos/` directory. Keep the original package, model weights, index, credentials and private logs outside public Git history. Example layout:
```text
videos/
  V1.mp4
  V2.mp4
```

Required interface:
```bash
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

Generate the required contact sheet (reads supplied videos for evidence only; search itself never reads video):
```bash
python main.py contact-sheet --videos videos --queries queries.json --answers answers.json --out results/contact_sheet.jpg
```

The CLI accepts arbitrary paths, video filename stems and query text. Optional indexing controls: `--fps 2`, `--batch-size 16`, `--device cpu|cuda|auto`, `--threads 4`. For search, `--metrics results/search_metrics.json` chooses the latency report path. Index metrics are written to `index/index_metrics.json`; copy that file into `results/` for submission. Results are in the same order as input.

Input:
```json
[{"id":"example","text":"a red bus"}]
```

Output schema (fictional example, not a prediction):
```json
[{"id":"example","status":"FOUND","video_id":"clip-A","time_s":12.5,"score":0.285}]
```

### Index artifacts

- `embeddings.npy`: float32 matrix, loaded without pickle.
- `metadata.json`: schema/model/preprocessing identifiers, sample FPS, dimensions, and one video ID/actual PTS per row.
- `index_metrics.json`: index build measurements, excluded from reported data index size.

A second process checks index compatibility, shape, normalization and dtype, then searches without video decoding or image inference.

## Verification

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests use a deterministic test-only encoder and generated synthetic MP4s; they verify timestamp sampling, full-frame padding, exact ranking, custom video IDs and paths, persisted search after hiding all videos, query validation, and contact-sheet generation. They check engineering behavior, not CLIP accuracy. The real model is evaluated separately on the supplied clips; see [checkpoint notes](results/CHECKPOINT_1_NOTES.md), [answers](answers.json), and [contact sheet](results/contact_sheet.jpg).

## Public submission

Commit runnable code, README, queries, answers, contact sheet, measured metrics, notes, agent log, changelog, and the dataset attribution. **Do not commit footage or model weights, the local index, credentials, or the original ZIP.**

## References

- Radford et al. (2021), [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html).
- [OpenAI CLIP](https://github.com/openai/CLIP).
- [Hugging Face pretrained model and weights](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268). CLIP inference uses the Transformers implementation; no upstream source code has been copied.
- [PyAV](https://pyav.org/), [NumPy](https://numpy.org/), and [Pillow](https://python-pillow.org/).
- MEVA dataset: see [CREDIT.txt](CREDIT.txt) for source and CC BY 4.0 attribution.
