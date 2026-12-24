"""Experimental motion-guided crops, using only supplied footage and no detector.

This is an optional diagnostic pass on an existing regional index.
"""
from __future__ import annotations
import argparse
import json
import math
import re
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_opening, label, find_objects
from retrieval.encoder import ClipEncoder, normalize
from retrieval.index import load_index, read_queries, write_json
from retrieval.regions import load_regions, fused_scores
from retrieval.video import list_videos, sample_video


def grayscale(image):
    return np.asarray(image.convert("L").resize((320, 180), Image.Resampling.BILINEAR),
                      dtype=np.float32)


def overlap(a, b):
    inter = max(0, min(a[2], b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    aa=(a[2]-a[0])*(a[3]-a[1]); bb=(b[2]-b[0])*(b[3]-b[1])
    return inter/(aa+bb-inter) if aa+bb-inter else 0


def propose(gray, before, after, background, size, limit=2):
    """Select bounded crops around image changes, not query-specific coordinates."""
    delta = np.maximum(np.abs(gray-before), np.abs(gray-after))
    bg = np.abs(gray-background)
    mask = (delta > 13) | ((bg > 24) & (delta > 5))
    if mask.mean() > .24:  # avoid generating many crops on a camera cut/pan
        return []
    mask = binary_opening(mask, structure=np.ones((2,2),dtype=bool))
    mask = binary_dilation(mask, structure=np.ones((5,5),dtype=bool))
    labels, count = label(mask)
    height, width = gray.shape
    W,H=size
    candidates = []
    for i, region in enumerate(find_objects(labels), start=1):
        if region is None: continue
        sy,sx=region
        member=(labels[region]==i)
        area=int(member.sum())
        if area<20 or area>0.17*width*height: continue
        x1,x2=sx.start*W/width,sx.stop*W/width
        y1,y2=sy.start*H/height,sy.stop*H/height
        side=round(min(.66*min(W,H), max(.29*min(W,H),1.7*max(x2-x1,y2-y1))))
        left=round((x1+x2-side)/2);top=round((y1+y2-side)/2)
        left=max(0,min(W-side,left));top=max(0,min(H-side,top))
        box=(left,top,left+side,top+side)
        energy=float(delta[region][member].mean())*math.sqrt(area)
        candidates.append((energy,box))
    out=[]
    for _,box in sorted(candidates, reverse=True):
        if all(overlap(box,b)<.55 for b in out):
            out.append(box)
        if len(out)==limit: break
    return out


def motion_index(videos,index,out,encoder,batch_size=24):
    meta,gv=load_index(index,encoder);cfg,lv,grid_rows=load_regions(index,meta,gv)
    paths=list_videos(videos);sample_fps=meta["sample_fps"];stride=cfg["stride"]
    buf=[];chunks=[];records=[];start=perf_counter()
    def flush():
        if buf:
            chunks.append(encoder.encode_images(buf))
            buf.clear()
    all_rows=meta["frames"]
    for path in paths:
        ids=[j for j in grid_rows if all_rows[int(j)]["video_id"]==path.stem]
        thumbs=[]; times=[]
        # First pass estimates each clip's stationary background.
        for k,s in enumerate(sample_video(path,sample_fps)):
            if k%stride==0:
                thumbs.append(grayscale(s.image));times.append(s.time_s)
        if len(ids)!=len(thumbs) or any(abs(times[i]-all_rows[int(j)]["time_s"])>1e-6 for i,j in enumerate(ids)):
            raise ValueError("Motion frames don't align with regional index")
        thumb=np.stack(thumbs);background=np.median(thumb,axis=0)
        count=0;n=0
        for k,s in enumerate(sample_video(path,sample_fps)):
            if k%stride: continue
            bounds=propose(thumb[n],thumb[max(0,n-1)],thumb[min(len(thumb)-1,n+1)],background,s.image.size)
            for rect in bounds:
                buf.append(s.image.crop(rect))
                records.append({"row":int(ids[n]),"box_xyxy":list(rect)})
                count+=1
                if len(buf)>=batch_size: flush()
            n+=1
        print(f"Motion crops from {path.stem}: {count}",flush=True)
    flush()
    vectors=np.concatenate(chunks,axis=0).astype(np.float32)
    if len(vectors)!=len(records): raise RuntimeError("Motion index misalignment")
    out.mkdir(parents=True,exist_ok=True)
    np.save(out/"motion_embeddings.npy",vectors,allow_pickle=False)
    write_json(out/"motion_records.json",records)
    write_json(out/"motion_metrics.json",{"vectors":len(records),"time_s":round(perf_counter()-start,4),
            "index_bytes":sum((out/name).stat().st_size for name in ("motion_embeddings.npy","motion_records.json")),
            "timing_scope":"two sampled video passes, motion proposals, cropping, CLIP image encoding and index writes; model startup excluded"})
    return vectors,records


def caption(text):
    return re.sub(r"^\s*(?:find|show|locate|identify)(?:\s+me)?\s+","",text,flags=re.I).strip() or text


def evaluate(index, motion, queries, encoder):
    meta,g=load_index(index,encoder);cfg,l,rows=load_regions(index,meta,g)
    m=np.load(motion/"motion_embeddings.npy",allow_pickle=False)
    records=json.loads((motion/"motion_records.json").read_text())
    q=read_queries(queries)
    results=[]
    for entry in q:
        a,b=encoder.encode_text([entry["text"],caption(entry["text"])])
        text=normalize(.5*a+.5*b)
        score,global_scores,_,_=fused_scores(g,l,rows,text,.35)
        # Motion crops are also local evidence; never replace the global score.
        motion_scores=m@text
        best_motion=np.full(len(g),-1.0,dtype=np.float32)
        for k,r in enumerate(records):
            best_motion[r["row"]]=max(best_motion[r["row"]],motion_scores[k])
        proposal=global_scores+.35*np.maximum(0,best_motion-global_scores)
        scores=np.maximum(score,proposal)
        best=int(scores.argmax())
        r=meta["frames"][best]
        results.append({"id":entry["id"],"status":"FOUND","video_id":r["video_id"],
                        "time_s":round(r["time_s"],6),"score":round(float(scores[best]),6)})
    return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--videos",type=Path,required=True)
    p.add_argument("--index",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--queries",type=Path,required=True)
    p.add_argument("--device",default="auto",choices=("auto","cpu","cuda"))
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--skip-build",action="store_true")
    args=p.parse_args()
    e=ClipEncoder(args.device,args.threads)
    if not args.skip_build: motion_index(args.videos,args.index,args.out,e)
    result=evaluate(args.index,args.out,args.queries,e)
    write_json(args.out/"motion_answers.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
