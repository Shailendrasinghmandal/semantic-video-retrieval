"""Reproduce text-only ablations on the unchanged global/regional index.

This is diagnostic code, not the production search path. All prompt variants
are generated from arbitrary query text, with no clip IDs or answer timestamps.
"""
import argparse
from pathlib import Path
import re

import numpy as np
from retrieval.encoder import ClipEncoder, normalize
from retrieval.index import load_index, read_queries, write_json
from retrieval.prompts import caption_text
from retrieval.regions import load_regions, fused_scores

VERBS = (
    "bending|reaching|getting|standing|walking|running|sitting|riding|holding|"
    "picking|lifting|carrying|turning|opening|closing|moving|leaning|talking|"
    "drinking|eating|looking|placing|taking|pushing|pulling|jumping|kneeling|"
    "stretching|crossing"
)
PATTERN = re.compile(
    rf"^(?P<subject>(?:a\s+|the\s+)?(?:person|someone|man|woman|people|pedestrian))"
    rf"\s+(?:in|wearing|with)\s+(?P<attrs>.*?)\s+(?P<action>(?:{VERBS}|wearing)\b.*)$", re.I)


def focus(text):
    match = PATTERN.match(text)
    if match:
        return match["subject"] + " " + match["action"]
    return text


def top(scores, metadata):
    index = int(scores.argmax())
    return {**metadata["frames"][index], "score": round(float(scores[index]), 6)}


def prompt_ablation(meta, global_vectors, local, rows, queries, encoder):
    descriptions = [caption_text(q["text"]) for q in queries]
    focuses = [focus(c) for c in descriptions]
    texts = [t for q,c,f in zip(queries, descriptions, focuses) for t in (q["text"],c,f)]
    vectors = encoder.encode_text(texts).reshape(len(queries), 3, -1)
    results = []
    for q, c, f, (orig, cleaned, focused) in zip(queries, descriptions, focuses, vectors):
        item = {"id": q["id"], "clean": c, "focus": f}
        variants = {
            "global_clean": (cleaned, 0.0),
            "region_clean": (cleaned, .65),
            "mixed_caption_conservative": (normalize(.5*orig+.5*cleaned), .35),
            "mixed_action_conservative": (normalize(.25*orig+.25*cleaned+.50*focused), .35),
            "mixed_action_regional": (normalize(.25*orig+.25*cleaned+.50*focused), .65),
        }
        for name, (vec, weight) in variants.items():
            scores, _, _, _ = fused_scores(global_vectors, local, rows, vec, weight)
            item[name] = top(scores, meta)
        global_scores = global_vectors @ normalize(.5*orig+.5*cleaned)
        local_vec = normalize(.25*orig+.25*cleaned+.5*focused)
        local_best = (local.reshape(-1, global_vectors.shape[1]) @ local_vec).reshape(len(rows), local.shape[1]).max(axis=1)
        scores = global_scores.copy()
        scores[rows] += .65 * np.maximum(0, local_best-global_scores[rows])
        item["context_global_action_local"] = top(scores, meta)
        results.append(item)
    return results


def facet_ablation(meta, global_vectors, local, rows, queries, encoder):
    flat = local.reshape(-1, global_vectors.shape[1])
    results = []
    for q in queries:
        cleaned = caption_text(q["text"])
        match = PATTERN.match(cleaned)
        if not match:
            continue
        attrs=[x.strip() for x in re.split(r",\s*(?:and\s+)?|\s+and\s+",match["attrs"]) if x.strip()]
        if not attrs:
            continue
        action = match["subject"]+" "+match["action"]
        texts = [q["text"], cleaned, action] + ["a person with "+a for a in attrs]
        v=encoder.encode_text(texts)
        full=normalize(.5*v[0]+.5*v[1]); gs=global_vectors@full
        lfull=flat@full; la=flat@v[2]; lattrs=flat@v[3:].T
        item={"id":q["id"],"texts":texts}
        configs={
            "conjunctive_mean": .4*lfull+.35*la+.25*lattrs.mean(axis=1),
            "conjunctive_min": .35*lfull+.4*la+.25*lattrs.min(axis=1),
            "action_local": .3*lfull+.7*la,
        }
        for name, ls in configs.items():
            localmax=ls.reshape(len(rows),local.shape[1]).max(axis=1)
            scores=gs.copy()
            scores[rows]+=.65*np.maximum(0,localmax-gs[rows])
            result=top(scores,meta)
            per_video={}
            for vid in dict.fromkeys(x["video_id"] for x in meta["frames"]):
                ids=[j for j,x in enumerate(meta["frames"]) if x["video_id"]==vid]
                j=ids[int(scores[ids].argmax())]
                per_video[vid]={"time_s":meta["frames"][j]["time_s"],"score":round(float(scores[j]),6)}
            result["per_video_max"]=per_video
            item[name]=result
        mat=np.stack([lfull,la,*lattrs.T],axis=1)
        z=(mat-mat.mean(axis=0))/np.maximum(mat.std(axis=0),1e-6)
        zv=.30*z[:,0]+.4*z[:,1]+.30*z[:,2:].mean(axis=1)
        localz=zv.reshape(len(rows),local.shape[1]).max(axis=1)
        gsz=(gs-gs.mean())/max(gs.std(),1e-6)
        score=gsz.copy();score[rows]+=.65*np.maximum(0,localz-gsz[rows])
        item["standardized_facet"]=top(score,meta)
        results.append(item)
    return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--index",type=Path,required=True)
    p.add_argument("--queries",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--facet-out",type=Path,required=True)
    p.add_argument("--device",default="auto",choices=("auto","cpu","cuda"))
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    enc=ClipEncoder(args.device,args.threads)
    meta,glob=load_index(args.index,enc)
    cfg,local,rows=load_regions(args.index,meta,glob)
    queries=read_queries(args.queries)
    write_json(args.out,prompt_ablation(meta,glob,local,rows,queries,enc))
    write_json(args.facet_out,facet_ablation(meta,glob,local,rows,queries,enc))


if __name__=="__main__": main()
