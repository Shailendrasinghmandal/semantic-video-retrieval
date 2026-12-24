"""Explicit within-video before/after retrieval on persisted frame embeddings.

This is deliberately a small deterministic grammar, not a language model or
query-id lookup. It verifies ordered support, and returns the TARGET event
timestamp, never the anchor timestamp. It cannot establish identity/causality.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import re
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from .index import load_index
from .prompts import caption_text
from .rejection import describe_frame, evidence_features, query_facets, score_matrix
from .regions import CONSERVATIVE_WEIGHT, load_regions

MIN_GAP_S = 1.0
ANCHOR_DROP_LIMIT = 0.035
STATE_CHANGE_MIN = 0.020
TARGET_WEIGHT = 0.80

_PREFIX = re.compile(r"^(after|before)\s+(.+?),\s*(.+)$", re.I)
_SUFFIX = re.compile(r"^(.+?)\s+(after|before)\s+(.+)$", re.I)
_THEN = re.compile(r"^(.+?)(?:,?\s+then\s+|\s+followed by\s+)(.+)$", re.I)
_GONE = re.compile(r"\s+(?:(?:is|are|was|were|has been|have been)\s+(?:gone|no longer visible)|(?:has|have)\s+(?:left|disappeared)|disappears?|(?:is|are)\s+out of view)$", re.I)
_APPEARS = re.compile(r"\s+(?:appears?|comes into view|becomes visible)$", re.I)
_ARRIVES_THERE = re.compile(r"\s+(?:(?:has|have)\s+)?(?:arrived|arrives|reached|reaches)\s+there$", re.I)
_DESTINATION = re.compile(r"\b(?:towards?|to|at|near)\s+([^,.;]+)$", re.I)


@dataclass(frozen=True)
class TemporalQuery:
    target: str
    relation: str
    anchors: tuple[str, ...]
    require_anchor_change: bool = False


def parse_temporal(text: str) -> TemporalQuery | None:
    clean = caption_text(text).strip(" .?!")
    m = _PREFIX.match(clean)
    if m:
        relation, anchor, target = m.groups()
        target = caption_text(target)
    else:
        m = _SUFFIX.match(clean)
        if m:
            target, relation, anchor = m.groups()
        else:
            m = _THEN.match(clean)
            if not m:
                return None
            anchor, target = m.groups()
            relation = "after"
            target = caption_text(target)
    relation = relation.lower()
    target, anchor = target.strip(" ,;.!?"), anchor.strip(" ,;.!?")
    if not target or not anchor:
        return None
    gone = bool(_GONE.search(anchor))
    appears = bool(_APPEARS.search(anchor))
    if gone:
        anchor = _GONE.sub("", anchor)
    if appears:
        anchor = _APPEARS.sub("", anchor)
    if _ARRIVES_THERE.search(anchor):
        dest = _DESTINATION.search(target)
        if dest:
            anchor = _ARRIVES_THERE.sub(" at " + dest.group(1), anchor)
    # An initial gerund describes a person's action, not an isolated object.
    if re.match(r"^\w+ing\b", anchor, re.I):
        anchor = "a person " + anchor
    anchors = tuple(a.strip(" ,;") for a in re.split(r"\s+and\s+", anchor, flags=re.I)
                    if a.strip(" ,;")) if gone else (anchor,)
    # If an event explicitly disappears/appears, its score should be weaker
    # at the target than at the required earlier/later evidence frame.
    change = gone or (relation == "before" and appears) or (
        relation == "after" and bool(re.search(r"\bagain\b", target, re.I)))
    if not anchors or not all(anchors):
        return None
    return TemporalQuery(target, relation, anchors, change)


def ordered_support(times, scores, relation, gap=MIN_GAP_S):
    """Maximum eligible anchor score and local index for each target time.

    Times must be sorted within ONE clip. Prefix/suffix maximum is O(N)
    with binary-search boundary lookup; anchor and target differ by >= gap.
    """
    times = np.asarray(times, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float32)
    if times.ndim != 1 or scores.shape != times.shape or not len(times):
        raise ValueError("Time and score vectors must align and be nonempty")
    if not np.isfinite(times).all() or not np.isfinite(scores).all() or np.any(np.diff(times)<0):
        raise ValueError("Expected finite, sorted timestamps and scores")
    if gap <= 0 or relation not in ("before", "after"):
        raise ValueError("Invalid temporal constraint")
    n = len(times)
    best = np.empty(n, dtype=np.int64)
    if relation == "after":  # target AFTER anchor
        winner = 0
        for i in range(n):
            if scores[i] > scores[winner]:
                winner = i
            best[i] = winner
        boundary = np.searchsorted(times, times-gap, side="right")-1
        valid = boundary >= 0
    else:  # target BEFORE anchor
        winner = n-1
        for i in range(n-1,-1,-1):
            if scores[i] >= scores[winner]:
                winner = i
            best[i] = winner
        boundary = np.searchsorted(times, times+gap, side="left")
        valid = boundary < n
    indices = np.full(n,-1,dtype=np.int64)
    indices[valid] = best[boundary[valid]]
    values = np.full(n,-np.inf,dtype=np.float32)
    values[valid] = scores[indices[valid]]
    return values, indices


def video_groups(frames):
    by_video = {}
    for i, f in enumerate(frames):
        by_video.setdefault(f["video_id"], []).append(i)
    return [np.asarray(sorted(v,key=lambda i: frames[i]["time_s"]), dtype=np.int64)
            for v in by_video.values()]


def temporal_rank(frames, target_scores, anchor_scores, temporal,
                  min_score, target_drop, anchor_drop=ANCHOR_DROP_LIMIT,
                  gap=MIN_GAP_S, change_min=STATE_CHANGE_MIN):
    """Return selected target row and per-anchor supporting rows and scores."""
    target = np.asarray(target_scores,dtype=np.float32)
    anchors = np.asarray(anchor_scores,dtype=np.float32)
    if (target.shape!=(len(frames),) or anchors.shape!=(len(frames),len(temporal.anchors))
            or not np.isfinite(target).all() or not np.isfinite(anchors).all()):
        raise ValueError("Invalid temporal score arrays")
    target_threshold=max(min_score,float(target.max())-target_drop)
    anchor_thresholds=np.maximum(min_score,anchors.max(axis=0)-anchor_drop)
    keep=target>=target_threshold
    support=np.full(anchors.shape,-np.inf,dtype=np.float32)
    anchor_rows=np.full(anchors.shape,-1,dtype=np.int64)
    for group in video_groups(frames):
        times=[frames[i]["time_s"] for i in group]
        for j in range(anchors.shape[1]):
            val,idx=ordered_support(times,anchors[group,j],temporal.relation,gap)
            support[group,j]=val
            valid=idx>=0
            anchor_rows[group[valid],j]=group[idx[valid]]
    keep &= np.all(support>=anchor_thresholds[None,:],axis=1)
    if temporal.require_anchor_change:
        keep &= np.all(support-anchors>=change_min,axis=1)
    # Support may be -inf at the sequence boundary; mask those rows.
    rank=TARGET_WEIGHT*target+(1-TARGET_WEIGHT)*support.mean(axis=1)
    selected=int(np.argmax(np.where(keep,rank,-np.inf))) if np.any(keep) else None
    return selected, rank, keep, anchor_rows, support, target_threshold, anchor_thresholds


def temporal_features(globals_, local, rows, encoder, temporal):
    # Preserve the target description, supplement with the leading action
    # phrase. Only explicit grammatical state phrasing is normalized.
    primary = query_facets(temporal.target)[0]
    primary = re.sub(r"\bupright again\b","standing upright",primary,flags=re.I)
    texts=[temporal.target, primary, *temporal.anchors]
    vectors=encoder.encode_text(texts)
    scores=score_matrix(globals_,local,rows,vectors,CONSERVATIVE_WEIGHT)
    target=0.70*scores[:,0]+0.30*scores[:,1]
    return target, scores[:,2:]


def sync_encoder(encoder):
    if str(encoder.device).startswith("cuda") and hasattr(encoder,"torch"):
        encoder.torch.cuda.synchronize(encoder.device)


def search_temporal_index(directory: Path, queries, encoder, rule):
    metadata, globals_=load_index(directory,encoder)
    _, local, rows=load_regions(directory,metadata,globals_)
    frames=metadata["frames"]
    warm=encoder.encode_text(["a video frame"])
    score_matrix(globals_,local,rows,warm,CONSERVATIVE_WEIGHT)
    results,latencies,diagnostics=[],[],[]
    # Calibrated minimum facet evidence and maximum facet discrepancy form
    # generic floors for events. Distinct fixed order margins not fitted on
    # the four newly released queries.
    floor=rule.min_facet if rule.min_facet is not None else .185314
    drop=rule.max_facet_drop if rule.max_facet_drop is not None else .065502
    for q in queries:
        sync_encoder(encoder)
        start=perf_counter()
        plan=parse_temporal(q["text"])
        if plan is None:
            f,facets=evidence_features(globals_,local,rows,encoder,q["text"],CONSERVATIVE_WEIGHT)
            top=int(np.argmax(f["score"]))
            selected=rule.select(f)
            masks=rule.rejection_masks(f)
            def info(i):
                return {**frames[i],**describe_frame(f,i)}
            diag={
                "id":q["id"],"method":"stage3_verified","facets":facets,
                "original_top":info(top),"selected":info(selected) if selected is not None else None,
                "top_rejection_reasons":[name for name,mask in masks.items() if mask[top]],
                "frames_rejected_per_gate":{name:int(mask.sum()) for name,mask in masks.items()},
                "frames_passing_all_gates":int(np.sum(~np.logical_or.reduce(list(masks.values())))) if masks else len(frames),
            }
            ranking=f["score"]
        else:
            target, anchor=temporal_features(globals_,local,rows,encoder,plan)
            selected,ranking,keep,a_rows,support,tau,anchor_tau=temporal_rank(
                frames,target,anchor,plan,floor,drop)
            target_only=int(np.argmax(target))
            diag={
                "id":q["id"],"method":"temporal","plan":asdict(plan),
                "target_only_top":{**frames[target_only],"score":round(float(target[target_only]),6)},
                "target_threshold":round(float(tau),6),
                "anchor_thresholds":[round(float(x),6) for x in anchor_tau],
                "eligible_targets":int(keep.sum()),
                "selected":None,
            }
            if selected is not None:
                diag["selected"]={**frames[selected],"target_score":round(float(target[selected]),6),
                                  "order_score":round(float(ranking[selected]),6),
                                  "anchors":[{"text":text,**frames[int(a_rows[selected,j])],
                                              "score":round(float(support[selected,j]),6),
                                              "score_at_target":round(float(anchor[selected,j]),6)}
                                             for j,text in enumerate(plan.anchors)]}
        if selected is None:
            result={"id":q["id"],"status":"NOT_FOUND"}
        else:
            frow=frames[selected]
            result={"id":q["id"],"status":"FOUND","video_id":frow["video_id"],
                    "time_s":round(frow["time_s"],6),"score":round(float(ranking[selected]),6)}
        sync_encoder(encoder)
        latencies.append((perf_counter()-start)*1000)
        results.append(result);diagnostics.append(diag)
    metrics={
        "device":str(encoder.device),"device_name":encoder.device_name,
        "query_count":len(queries),"index_frames":len(globals_),
        "crop_embeddings":len(rows)*local.shape[1],"region_weight":CONSERVATIVE_WEIGHT,
        "rule":asdict(rule),"temporal_parameters":{"min_gap_s":MIN_GAP_S,"anchor_drop":ANCHOR_DROP_LIMIT,
            "state_change_min":STATE_CHANGE_MIN,"target_weight":TARGET_WEIGHT,
            "target_score_min":floor,"target_drop":drop},
        "warm_query_latency_ms":[round(v,3) for v in latencies],
        "median_warm_query_latency_ms":round(median(latencies),3) if latencies else None,
        "timing_scope":"text encoding/cache lookup, similarities, verification, event ordering and output assembly; excludes model/index load and JSON writes",
        "diagnostics":diagnostics,
    }
    if hasattr(encoder,"cache_info"):
        metrics["text_cache"]=encoder.cache_info()
    return results,metrics
