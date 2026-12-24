"""Open-set evidence verification on the stored Stage 2 index.

Text facets and contrastive alternatives are generated from query syntax,
not from video names, query identifiers, annotations or answer timestamps.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from .encoder import normalize
from .index import load_index
from .prompts import caption_text, encode_query
from .regions import CONSERVATIVE_WEIGHT, fused_scores, load_regions

# Shallow phrase segmentation; keep modifiers and object nouns together.
_SPLIT = re.compile(
    r"\s+(?:to the left of|to the right of|in front of|next to|"
    r"on top of|at the edge of|in the foreground of|across|beside|behind|"
    r"between|near|towards?|wearing|with|after|before|as|on|in|at|past)\s+",
    re.I,
)
_COLORS = ("black", "white", "red", "orange", "yellow", "green", "blue",
           "purple", "pink", "brown", "gray")
_COLOR = re.compile(r"\b(" + "|".join(_COLORS) + r"|grey)\b", re.I)
_DISJUNCTION = re.compile(r"\b(?:" + "|".join(_COLORS) + r")\s+or\s+(?:" +
                          "|".join(_COLORS) + r")\b", re.I)


def query_facets(text: str) -> list[str]:
    caption = caption_text(text).strip(" .?!")
    # Cut only on common relation/scene markers; keep 'of' phrases intact.
    chunks = [p.strip(" ,;:.?!") for p in _SPLIT.split(caption)]
    return list(dict.fromkeys(p for p in chunks if len(p.split()) >= 1 and p)) or [caption]


def color_alternatives(facet: str) -> list[str]:
    # Ambiguous colors (e.g. pink or red) are not a strict color claim.
    if _DISJUNCTION.search(facet):
        return []
    matches = list(_COLOR.finditer(facet))
    if len(matches) != 1:
        return []
    m = matches[0]
    target = m.group().lower().replace("grey", "gray")
    return [facet[:m.start()] + c + facet[m.end():] for c in _COLORS if c != target]


def score_matrix(globals_, local, rows, queries, weight=CONSERVATIVE_WEIGHT):
    """N frames x P text vectors; same regional fusion as Stage 2."""
    text = normalize(queries)
    gs = np.clip(globals_ @ text.T, -1., 1.)
    ls = np.clip(local.reshape(-1, globals_.shape[1]) @ text.T, -1., 1.)
    ls = ls.reshape(len(rows), local.shape[1], len(text)).max(axis=1)
    gs[rows] += weight * np.maximum(0., ls - gs[rows])
    return gs


@dataclass(frozen=True)
class RejectionRule:
    min_score: float | None
    max_score_drop: float | None
    min_facet: float | None
    max_facet_drop: float | None
    max_color_conflict: float | None
    max_primary_drop: float | None = None

    @classmethod
    def from_json(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = cls(**data)
        for k, v in asdict(cfg).items():
            if v is not None and (not np.isfinite(v) or
                                   not (-1 <= v <= 1 if k.startswith("min_") else 0 <= v <= 2)):
                raise ValueError(f"Invalid rejection threshold: {k}")
        return cfg

    def rejection_masks(self, f):
        pairs = {
            "weak_full_match": ("score", self.min_score, np.less),
            "too_far_from_top_rank": ("score_drop", self.max_score_drop, np.greater),
            "weak_facet": ("min_facet", self.min_facet, np.less),
            "inconsistent_facet": ("facet_drop", self.max_facet_drop, np.greater),
            "weak_primary_entity": ("primary_drop", self.max_primary_drop, np.greater),
            "contradictory_color": ("color_conflict", self.max_color_conflict, np.greater),
        }
        return {name: compare(f[key], value) for name, (key, value, compare) in pairs.items()
                if value is not None}

    def select(self, f):
        """Choose best full-query rank among verified frames; None if no frame passes."""
        tests = self.rejection_masks(f)
        keep = np.ones(len(f["score"]), dtype=bool)
        for mask in tests.values():
            keep &= ~mask
        if not np.any(keep):
            return None
        return int(np.argmax(np.where(keep, f["score"], -np.inf)))


def evidence_features(globals_, local, rows, encoder, text, weight=CONSERVATIVE_WEIGHT):
    # Preserve Stage 2 full-query embeddings and rank.
    q = encode_query(encoder, text, "ensemble")
    scores, *_ = fused_scores(globals_, local, rows, q, weight)
    facets = query_facets(text)
    groups = [color_alternatives(p) for p in facets]
    # Each original facet and its contrastive colors are encoded in one batch.
    prompts = facets + [a for group in groups for a in group]
    vectors = encoder.encode_text(prompts)
    m = score_matrix(globals_, local, rows, vectors, weight)
    fm = m[:, :len(facets)]
    color_conflict = np.zeros(len(scores), dtype=np.float32)
    cursor = len(facets)
    for i, group in enumerate(groups):
        if group:
            alt = m[:, cursor:cursor + len(group)].max(axis=1)
            color_conflict = np.maximum(color_conflict, alt - fm[:, i])
        cursor += len(group)
    return {
        "score": scores,
        "score_drop": scores.max() - scores,
        "min_facet": fm.min(axis=1),
        "facet_drop": (fm.max(axis=0)[None, :] - fm).max(axis=1),
        "primary_drop": fm[:, 0].max() - fm[:, 0],
        "color_conflict": color_conflict,
    }, facets


def describe_frame(f, i):
    return {name: round(float(values[i]), 6) for name, values in f.items()}


def search_verified_index(directory, queries, encoder, rule, region_weight=None):
    metadata, globals_ = load_index(directory, encoder)
    _, local, rows = load_regions(directory, metadata, globals_)
    weight = CONSERVATIVE_WEIGHT if region_weight is None else region_weight
    warm = encoder.encode_text(["a video frame"])
    score_matrix(globals_, local, rows, warm, weight)
    results, latencies, diagnostics = [], [], []
    for q in queries:
        start = perf_counter()
        f, facets = evidence_features(globals_, local, rows, encoder, q["text"], weight)
        top = int(np.argmax(f["score"]))
        selected = rule.select(f)
        masks = rule.rejection_masks(f)
        def row_info(i):
            return {**metadata["frames"][i], **describe_frame(f, i)}
        diag = {
            "id": q["id"], "facets": facets, "original_top": row_info(top),
            "selected": row_info(selected) if selected is not None else None,
            "top_rejection_reasons": [name for name, mask in masks.items() if mask[top]],
            "frames_rejected_per_gate": {name: int(mask.sum()) for name, mask in masks.items()},
            "frames_passing_all_gates": int(np.sum(~np.logical_or.reduce(list(masks.values())))) if masks else len(globals_),
        }
        if selected is None:
            result = {"id": q["id"], "status": "NOT_FOUND"}
        else:
            row = metadata["frames"][selected]
            result = {"id": q["id"], "status": "FOUND", "video_id": row["video_id"],
                      "time_s": round(row["time_s"], 6), "score": round(float(f["score"][selected]), 6)}
        latencies.append((perf_counter() - start) * 1000)
        results.append(result)
        diagnostics.append(diag)
    metrics = {
        "device": str(encoder.device), "device_name": encoder.device_name,
        "query_count": len(queries), "index_frames": len(globals_),
        "crop_embeddings": len(rows) * local.shape[1], "region_weight": weight,
        "rule": asdict(rule), "warm_query_latency_ms": [round(v, 3) for v in latencies],
        "median_warm_query_latency_ms": round(median(latencies), 3) if latencies else None,
        "mean_warm_query_latency_ms": round(float(np.mean(latencies)), 3) if latencies else None,
        "timing_scope": "full and facet text encoding, exact score scans, verification and output assembly; excludes startup, warmup, index/file I/O and visualization",
        "diagnostics": diagnostics,
    }
    return results, metrics
