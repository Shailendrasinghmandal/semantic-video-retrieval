"""Stage 2: multi-view regional embeddings aligned to the frozen global index.

Uniform overlapping crops cover the full field of view. No dataset-specific
regions, query templates, video IDs or relevance labels are used.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from PIL import Image

from .encoder import normalize
from .index import build_index, load_index, write_json
from .video import list_videos, sample_video
from .prompts import encode_query

REGION_SCHEMA = 1
REGION_WIDTH = 0.44
REGION_HEIGHT = 0.66
REGION_WEIGHT = 0.65  # raw-text experiment
CONSERVATIVE_WEIGHT = 0.35
BOXES = tuple(
    (x, y, x + REGION_WIDTH, y + REGION_HEIGHT)
    for y in (0.0, 1.0 - REGION_HEIGHT)
    for x in (0.0, (1.0 - REGION_WIDTH) / 2, 1.0 - REGION_WIDTH)
)
REGION_FILES = ("region_embeddings.npy", "region_rows.npy", "regions.json")


def crop_regions(image: Image.Image) -> list[Image.Image]:
    """Return six overlapping source-image crops in fixed row-major order."""
    width, height = image.size
    result = []
    for x1, y1, x2, y2 in BOXES:
        left = min(width - 1, max(0, round(x1 * width)))
        top = min(height - 1, max(0, round(y1 * height)))
        right = min(width, max(left + 1, round(x2 * width)))
        bottom = min(height, max(top + 1, round(y2 * height)))
        result.append(image.crop((left, top, right, bottom)))
    return result


def clear_regions(directory: Path):
    """Remove stale regions before generating a baseline-only index."""
    for name in (*REGION_FILES, "regional_index_metrics.json"):
        (directory / name).unlink(missing_ok=True)


def build_region_index(videos: Path, out: Path, encoder, fps=2.0,
                       batch_size=16, region_stride=2, region_batch_size=24,
                       base_index: Path | None = None):
    """Build global and crop embeddings; optionally reuse a known same-input baseline.

    Reuse is an explicit experiment option ONLY for the same unchanged footage.
    All video IDs and sampled presentation timestamps are revalidated. The
    normal assessment invocation builds its own global index from the videos.
    """
    if (not math.isfinite(fps) or fps <= 0 or batch_size < 1 or
            region_stride < 1 or region_batch_size < 1):
        raise ValueError("FPS, stride and batch sizes must be positive")
    out.mkdir(parents=True, exist_ok=True)
    if base_index is not None and base_index.resolve() == out.resolve():
        raise ValueError("Use a different output directory from --base-index")
    clear_regions(out)
    if base_index is None:
        base_metrics = build_index(videos, out, encoder, fps, batch_size)
    else:
        metadata, _ = load_index(base_index, encoder)
        if not math.isclose(metadata["sample_fps"], fps):
            raise ValueError("Reuse requires the same sampling FPS")
        for name in ("embeddings.npy", "metadata.json", "index_metrics.json"):
            shutil.copy2(base_index / name, out / name)
        base_metrics = json.loads((out / "index_metrics.json").read_text(encoding="utf-8"))
    metadata, globals_ = load_index(out, encoder)
    rows = metadata["frames"]
    timer = perf_counter()
    chunks, images, region_rows = [], [], []
    row_number = 0

    def flush():
        if images:
            vectors = normalize(encoder.encode_images(images))
            if vectors.ndim != 2 or vectors.shape != (len(images), globals_.shape[1]):
                raise ValueError("Regional embeddings do not align with global index")
            chunks.append(vectors)
            images.clear()

    for path in list_videos(videos):
        count = 0
        regions_for_clip = 0
        for sample in sample_video(path, metadata["sample_fps"]):
            if row_number >= len(rows):
                raise ValueError("More frames than in the global index")
            expected = rows[row_number]
            if (expected["video_id"] != sample.video_id or
                    not math.isclose(expected["time_s"], sample.time_s, abs_tol=1e-6)):
                raise ValueError("Input videos/timestamps differ from the global index")
            if count % region_stride == 0:
                region_rows.append(row_number)
                regions_for_clip += 1
                for crop in crop_regions(sample.image):
                    images.append(crop)
                    if len(images) >= region_batch_size:
                        flush()
            count += 1
            row_number += 1
        print(f"Regional frames from {path.stem}: {regions_for_clip} "
              f"({regions_for_clip * len(BOXES)} crops)", flush=True)
    flush()
    if row_number != len(rows) or not chunks:
        raise ValueError("Frames missing from regional pass")
    region_vectors = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
    region_vectors = region_vectors.reshape(len(region_rows), len(BOXES), globals_.shape[1])
    frame_rows = np.asarray(region_rows, dtype=np.int64)
    np.save(out / REGION_FILES[0], region_vectors, allow_pickle=False)
    np.save(out / REGION_FILES[1], frame_rows, allow_pickle=False)
    region_meta = {
        "schema_version": REGION_SCHEMA,
        "encoder": encoder.identity,
        "boxes_xyxy_normalized": BOXES,
        "stride": region_stride,
        "fusion_weight": REGION_WEIGHT,
        "global_frames": len(rows),
        "regional_frames": len(region_rows),
        "dimension": globals_.shape[1],
    }
    write_json(out / REGION_FILES[2], region_meta)
    elapsed = perf_counter() - timer
    region_bytes = sum((out / p).stat().st_size for p in REGION_FILES)
    metrics = {
        "device": str(encoder.device),
        "device_name": encoder.device_name,
        "encoder": encoder.identity,
        "baseline_reused": base_index is not None,
        "global_frames": len(rows),
        "regional_frames": len(region_rows),
        "crops_per_regional_frame": len(BOXES),
        "crop_embeddings": len(region_rows) * len(BOXES),
        "global_sample_fps": metadata["sample_fps"],
        "regional_sample_fps_approx": metadata["sample_fps"] / region_stride,
        "global_batch_size": base_metrics["batch_size"],
        "regional_batch_size": region_batch_size,
        "region_weight": REGION_WEIGHT,
        "global_indexing_time_s": base_metrics["indexing_time_s"],
        "regional_pass_time_s": round(elapsed, 4),
        "combined_indexing_time_s": round(base_metrics["indexing_time_s"] + elapsed, 4),
        "global_index_size_bytes": base_metrics["index_size_bytes"],
        "additional_index_bytes": region_bytes,
        "combined_index_size_bytes": base_metrics["index_size_bytes"] + region_bytes,
        "global_embedding_bytes": globals_.nbytes,
        "regional_embedding_bytes": region_vectors.nbytes,
        "timing_scope": "sum of measured global pass and additional regional pass (decode, crop, encode, write); excludes model loading, reuse/copy and final metrics write",
    }
    write_json(out / "regional_index_metrics.json", metrics)
    return metrics


def load_regions(directory: Path, metadata, globals_):
    cfg = json.loads((directory / REGION_FILES[2]).read_text(encoding="utf-8"))
    local = np.load(directory / REGION_FILES[0], allow_pickle=False)
    rows = np.load(directory / REGION_FILES[1], allow_pickle=False)
    if (cfg.get("schema_version") != REGION_SCHEMA or cfg.get("encoder") != metadata["encoder"]
            or cfg.get("global_frames") != len(globals_)
            or cfg.get("boxes_xyxy_normalized") != [list(box) for box in BOXES]):
        raise ValueError("Incompatible regional index; rebuild")
    if (rows.ndim != 1 or rows.dtype != np.int64 or len(rows) == 0
            or np.any(rows < 0) or np.any(rows >= len(globals_))
            or np.any(np.diff(rows) <= 0)):
        raise ValueError("Invalid regional frame alignment")
    if (cfg.get("regional_frames") != len(rows) or cfg.get("dimension") != globals_.shape[1]
            or local.shape != (len(rows), len(BOXES), globals_.shape[1])
            or local.dtype != np.float32 or not np.isfinite(local).all()
            or not np.allclose(np.linalg.norm(local, axis=-1), 1.0, atol=1e-4)):
        raise ValueError("Invalid regional embeddings")
    return cfg, local, rows


def fused_scores(globals_: np.ndarray, local: np.ndarray, rows: np.ndarray,
                 query: np.ndarray, weight: float = REGION_WEIGHT):
    """Preserve context and boost a frame only when its own local views help.

    G = cosine of the whole frame, L = maximum cosine among crops of that frame.
    S = G + weight * max(0, L - G) on regional frames; S = G otherwise.
    No regional score is transferred to a different timestamp.
    """
    if not 0 <= weight <= 1:
        raise ValueError("Region weight must be in [0, 1]")
    query = normalize(query)
    if query.shape != (globals_.shape[1],):
        raise ValueError("Text embedding dimension mismatch")
    global_scores = np.clip(globals_ @ query, -1.0, 1.0)
    local_scores = np.clip(local.reshape(-1, globals_.shape[1]) @ query, -1.0, 1.0)
    local_scores = local_scores.reshape(len(rows), local.shape[1])
    best_views = np.argmax(local_scores, axis=1)
    best_local = local_scores[np.arange(len(rows)), best_views]
    scores = global_scores.copy()
    scores[rows] += weight * np.maximum(0.0, best_local - global_scores[rows])
    return scores, global_scores, best_local, best_views


def search_region_index(directory: Path, queries, encoder, region_weight=None, prompt_mode="ensemble"):
    metadata, globals_ = load_index(directory, encoder)
    cfg, local, rows = load_regions(directory, metadata, globals_)
    weight = (CONSERVATIVE_WEIGHT if prompt_mode == "ensemble" else cfg["fusion_weight"]) if region_weight is None else region_weight
    warmup = encoder.encode_text(["a video frame"])[0]
    fused_scores(globals_, local, rows, warmup, weight)
    results, latencies, explanations = [], [], []
    row_to_local = {int(row): i for i, row in enumerate(rows)}
    for q in queries:
        start = perf_counter()
        query = encode_query(encoder, q["text"], prompt_mode)
        scores, global_scores, local_scores, views = fused_scores(globals_, local, rows, query, weight)
        i = int(np.argmax(scores))
        row = metadata["frames"][i]
        result = {"id": q["id"], "status": "FOUND", "video_id": row["video_id"],
                  "time_s": round(row["time_s"], 6), "score": round(float(scores[i]), 6)}
        local_i = row_to_local.get(i)
        explanation = {"id": q["id"], "global_cosine": round(float(global_scores[i]), 6),
                       "best_regional_cosine": None, "best_crop_xyxy_normalized": None}
        if local_i is not None:
            explanation["best_regional_cosine"] = round(float(local_scores[local_i]), 6)
            explanation["best_crop_xyxy_normalized"] = BOXES[int(views[local_i])]
        latencies.append((perf_counter() - start) * 1e3)
        results.append(result)
        explanations.append(explanation)
    metrics = {
        "device": str(encoder.device),
        "device_name": encoder.device_name,
        "query_count": len(queries),
        "index_frames": len(globals_),
        "crop_embeddings": len(rows) * local.shape[1],
        "region_weight": weight,
        "prompt_mode": prompt_mode,
        "warm_query_latency_ms": [round(v, 3) for v in latencies],
        "median_warm_query_latency_ms": round(median(latencies), 3) if latencies else None,
        "mean_warm_query_latency_ms": round(float(np.mean(latencies)), 3) if latencies else None,
        "timing_scope": "text encoding, global+regional exact cosine scans, fusion and result assembly; excludes startup, warmup, index/file I/O and visualization",
        "selected_frame_scores": explanations,
    }
    return results, metrics
