"""Persist an embedding matrix and aligned, timestamped frame metadata."""
from __future__ import annotations

import json
import math
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from .encoder import normalize
from .video import list_videos, sample_video

INDEX_VERSION = 1


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def build_index(videos: Path, out: Path, encoder, fps=2.0, batch_size=16):
    if not math.isfinite(fps) or fps <= 0 or batch_size < 1:
        raise ValueError("FPS and batch size must be positive and finite")
    paths = list_videos(videos)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    chunks = []
    images = []
    video_counts = {}
    start = perf_counter()

    def flush():
        if images:
            batch_vectors = normalize(encoder.encode_images(images))
            if batch_vectors.ndim != 2 or len(batch_vectors) != len(images):
                raise ValueError("Encoder output does not align with frames")
            chunks.append(batch_vectors)
            images.clear()

    for path in paths:
        count = 0
        for sample in sample_video(path, fps):
            count += 1
            rows.append({"video_id": sample.video_id, "time_s": sample.time_s})
            images.append(sample.image)
            if len(images) >= batch_size:
                flush()
        if not count:
            raise ValueError(f"No frames decoded from {path}")
        video_counts[path.stem] = count
        print(f"Indexed frames from {path.stem}: {count}", flush=True)
    flush()
    vectors = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
    if len(rows) != len(vectors):
        raise RuntimeError("Index metadata and vectors are misaligned")
    np.save(out / "embeddings.npy", vectors, allow_pickle=False)
    metadata = {"schema_version": INDEX_VERSION, "encoder": encoder.identity,
                "sample_fps": fps, "dimension": vectors.shape[1], "frames": rows}
    write_json(out / "metadata.json", metadata)
    elapsed = perf_counter() - start
    index_bytes = sum((out / p).stat().st_size for p in ("embeddings.npy", "metadata.json"))
    metrics = {
        "encoder": encoder.identity, "device": str(encoder.device),
        "device_name": encoder.device_name, "platform": platform.platform(),
        "python_version": platform.python_version(), "sample_fps": fps,
        "batch_size": batch_size, "videos": len(paths), "frames_processed": len(rows),
        "frames_by_video": video_counts, "embedding_dimension": vectors.shape[1],
        "index_size_bytes": index_bytes, "embedding_bytes": vectors.nbytes,
        "indexing_time_s": round(elapsed, 4),
        "timing_scope": "video decode, sampling, image encoding and index writes; excludes model loading",
    }
    write_json(out / "index_metrics.json", metrics)
    return metrics


def load_index(directory: Path, encoder=None):
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") != INDEX_VERSION:
        raise ValueError("Unsupported index schema")
    if encoder is not None and metadata.get("encoder") != encoder.identity:
        raise ValueError("Index encoder/preprocessing differs; rebuild the index")
    vectors = np.load(directory / "embeddings.npy", allow_pickle=False)
    rows = metadata["frames"]
    if vectors.ndim != 2 or not len(vectors) or len(vectors) != len(rows):
        raise ValueError("Invalid index shape or metadata")
    if vectors.shape[1] != metadata["dimension"] or vectors.dtype != np.float32:
        raise ValueError("Index dimension or dtype mismatch")
    if not np.isfinite(vectors).all() or not np.allclose(
        np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4
    ):
        raise ValueError("Index vectors must be finite and unit-normalized")
    return metadata, vectors


def read_queries(path: Path):
    queries = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(queries, list):
        raise ValueError("Queries must be a JSON array")
    seen = set()
    for query in queries:
        if (not isinstance(query, dict) or "id" not in query
                or not isinstance(query["id"], (str, int))
                or not isinstance(query.get("text"), str) or not query["text"].strip()):
            raise ValueError("Every query requires a string/integer id and nonempty text")
        if query["id"] in seen:
            raise ValueError("Query IDs must be unique")
        seen.add(query["id"])
    return queries


def rank_frame(vectors: np.ndarray, text_vector: np.ndarray):
    query = normalize(text_vector)
    if query.shape != (vectors.shape[1],):
        raise ValueError("Text embedding dimension mismatch")
    scores = vectors @ query
    # np.argmax deterministically picks the first index on ties.
    index = int(np.argmax(scores))
    return index, float(np.clip(scores[index], -1.0, 1.0))


def search_index(directory: Path, queries, encoder):
    metadata, vectors = load_index(directory, encoder)
    # Warm model kernels separately (not with any assessment query).
    warmup = encoder.encode_text(["a video frame"])[0]
    rank_frame(vectors, warmup)
    results, latency = [], []
    for query in queries:
        start = perf_counter()
        vector = encoder.encode_text([query["text"]])[0]
        row_index, score = rank_frame(vectors, vector)
        row = metadata["frames"][row_index]
        result = {"id": query["id"], "status": "FOUND",
                  "video_id": row["video_id"], "time_s": round(row["time_s"], 6),
                  "score": round(score, 6)}
        latency.append((perf_counter() - start) * 1e3)
        results.append(result)
    metrics = {
        "device": str(encoder.device), "device_name": encoder.device_name,
        "query_count": len(queries), "index_frames": len(vectors),
        "warm_query_latency_ms": [round(v, 3) for v in latency],
        "median_warm_query_latency_ms": round(median(latency), 3) if latency else None,
        "mean_warm_query_latency_ms": round(float(np.mean(latency)), 3) if latency else None,
        "timing_scope": "text tokenization/encoding, exact cosine scan and result assembly; excludes startup, warmup, file I/O and visualization",
    }
    return results, metrics
