"""Render actual target and ordered anchor evidence from benchmark diagnostics."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import textwrap
from PIL import Image, ImageDraw, ImageOps
from retrieval.contact import font
from retrieval.video import list_videos, nearest_frames


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--videos",type=Path,required=True)
    p.add_argument("--metrics",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    m=json.loads(a.metrics.read_text(encoding="utf-8"))
    ds=[d for d in m["diagnostics"] if d.get("method")=="temporal"]
    if not ds:raise ValueError("No temporal diagnostics")
    targets=defaultdict(list)
    groups=[]
    for d in ds:
        result=d.get("selected")
        seq=[]
        if result is not None:
            seq.append({**result,"label":"TARGET","text":d["plan"]["target"],"score":result["target_score"]})
            seq.extend({**r,"label":"ANCHOR"} for r in result["anchors"])
            seq.sort(key=lambda r:r["time_s"])
            for r in seq:targets[r["video_id"]].append(r["time_s"])
        groups.append(seq)
    paths={p.stem:p for p in list_videos(a.videos)}
    images={v:nearest_frames(paths[v],t) for v,t in targets.items()}
    w,h,header,margin=840,475,95,20
    cols=max(1,max(map(len,groups)))
    sheet=Image.new("RGB",(cols*(w+margin)+margin,len(groups)*(h+header+margin)+margin),"#edf2f7")
    draw=ImageDraw.Draw(sheet)
    for i,(d,seq) in enumerate(zip(ds,groups)):
        y=margin+i*(h+header+margin)
        if not seq:
            draw.text((margin,y+25),f"{d['id']}: NOT_FOUND — no ordered candidate passed",font=font(28),fill="#243b53")
        for j,r in enumerate(seq):
            x=margin+j*(w+margin)
            draw.text((x+4,y+5),f"{d['id']} {r['label']} | {r['video_id']} {r['time_s']:.1f}s | {r['score']:.4f}",
                      font=font(25),fill="#243b53")
            for k,line in enumerate(textwrap.wrap(r["text"],80)[:2]):
                draw.text((x+4,y+37+25*k),line,font=font(20),fill="#243b53")
            sheet.paste(ImageOps.pad(images[r["video_id"]][r["time_s"]],(w,h),color="#131e2a"),(x,y+header))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    sheet.save(a.out,quality=91)
    print(f"Saved {a.out}")
if __name__=="__main__":main()
