"""Development-only alternative: require action and location evidence in same crop.

Compare against the original temporal plan on the identical stored index.
No clip-specific crop, timestamp or query ID is used in scoring.
"""
import argparse
import json
import re
from pathlib import Path
import numpy as np
from retrieval.encoder import ClipEncoder, normalize
from retrieval.index import load_index, read_queries, write_json
from retrieval.regions import load_regions
from retrieval.rejection import RejectionRule
from retrieval.temporal import parse_temporal, temporal_features, temporal_rank

LOCATION=re.compile(r"\s+(?:in front of|next to|to the left of|to the right of|behind|beside|near|at)\s+",re.I)
BLEND=.35


def co_location(g,l,rows,encoder,text):
    parts=LOCATION.split(text,maxsplit=1)
    if len(parts)!=2 or not all(parts):
        return None
    e=normalize(encoder.encode_text(parts))
    global_joint=np.clip(g@e.T,-1.,1.).min(axis=1)
    # All phrases must score inside the SAME regional view before taking max.
    regional=np.clip(l.reshape(-1,g.shape[1])@e.T,-1.,1.).reshape(len(rows),l.shape[1],len(parts))
    local_joint=regional.min(axis=-1).max(axis=1)
    global_joint[rows]+=.35*np.maximum(0.,local_joint-global_joint[rows])
    return global_joint


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--index",type=Path,required=True)
    p.add_argument("--queries",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--config",type=Path,default=Path("rejection_config.json"))
    p.add_argument("--threads",type=int,default=6)
    args=p.parse_args()
    enc=ClipEncoder("cpu",args.threads);rule=RejectionRule.from_json(args.config)
    meta,g=load_index(args.index,enc);_,l,rows=load_regions(args.index,meta,g)
    frames=meta["frames"];results=[]
    for q in read_queries(args.queries):
        plan=parse_temporal(q["text"])
        if plan is None: continue
        target,anchor=temporal_features(g,l,rows,enc,plan)
        def result(t,a):
            i,r,keep,ar,ss,*_=temporal_rank(frames,t,a,plan,rule.min_facet,rule.max_facet_drop)
            return None if i is None else {"target":{**frames[i],"score":round(float(r[i]),6)},
              "anchors":[{**frames[int(ar[i,j])],"text":x,"score":round(float(ss[i,j]),6)} for j,x in enumerate(plan.anchors)],
              "eligible":int(keep.sum())}
        before=result(target,anchor)
        t=target.copy();a=anchor.copy()
        for j,text in enumerate([plan.target,*plan.anchors]):
            joint=co_location(g,l,rows,enc,text)
            if joint is not None:
                if j==0:t=(1-BLEND)*t+BLEND*joint
                else:a[:,j-1]=(1-BLEND)*a[:,j-1]+BLEND*joint
        after=result(t,a)
        results.append({"id":q["id"],"original":before,"colocation":after})
        print(results[-1],flush=True)
    write_json(args.out,{"blend":BLEND,"results":results})
if __name__=="__main__":main()
