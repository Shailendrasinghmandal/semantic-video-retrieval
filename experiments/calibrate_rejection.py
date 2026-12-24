"""Measure only labeled calibration queries; fit fixed evidence gates.

No calibration annotations are consulted at search time.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from retrieval.encoder import ClipEncoder
from retrieval.index import load_index, read_queries, write_json
from retrieval.regions import load_regions
from retrieval.rejection import RejectionRule, evidence_features, describe_frame


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=6)
    args=p.parse_args()
    labels=json.loads(args.labels.read_text(encoding="utf-8"))
    queries={q["id"]:q for q in read_queries(args.queries)}
    encoder=ClipEncoder(args.device,args.threads)
    meta,g=load_index(args.index,encoder)
    _,l,rows=load_regions(args.index,meta,g)
    features, anchors, details = {}, [], {}
    for label in labels:
        qid=label["id"]
        f, facets=evidence_features(g,l,rows,encoder,queries[qid]["text"])
        features[qid]=f
        top=int(np.argmax(f["score"]))
        data={"facets":facets,"top":{**meta["frames"][top],**describe_frame(f,top)}}
        if label["present"]:
            i=next(i for i,r in enumerate(meta["frames"])
                   if r["video_id"]==label["video_id"] and abs(r["time_s"]-label["time_s"])<1e-5)
            anchors.append(describe_frame(f,i))
            data["anchor"]={**meta["frames"][i],**anchors[-1]}
        details[qid]=data
        print(qid,data,flush=True)
    # Conservative envelope: all confirmed anchors pass even with a 0.005
    # numerical slack. Gates are fixed independently; use no held-out rows.
    slack=.005
    rule=RejectionRule(
        min_score=round(min(a["score"] for a in anchors)-slack,6),
        max_score_drop=round(max(a["score_drop"] for a in anchors)+slack,6),
        min_facet=round(min(a["min_facet"] for a in anchors)-slack,6),
        max_facet_drop=round(max(a["facet_drop"] for a in anchors)+slack,6),
        max_color_conflict=round(max(a["color_conflict"] for a in anchors)+slack,6),
        max_primary_drop=round(max(a["primary_drop"] for a in anchors)+slack,6),
    )
    from dataclasses import asdict
    for label in labels:
        qid=label["id"]
        f=features[qid]; i=rule.select(f)
        details[qid]["selected"]={**meta["frames"][i],**describe_frame(f,i)} if i is not None else None
        details[qid]["candidates_remaining_by_gate"]={k:int((~v).sum()) for k,v in rule.rejection_masks(f).items()}
        print(qid,"selected",details[qid]["selected"],flush=True)
    write_json(args.out,{"slack":slack,"rule":asdict(rule),"calibration":details})
    write_json(args.config,asdict(rule))
    print(rule,flush=True)

if __name__=="__main__":
    main()
