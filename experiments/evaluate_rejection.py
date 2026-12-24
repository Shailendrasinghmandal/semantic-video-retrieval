"""Summarize manual query-presence labels and evidence quality by fixed split."""
import argparse
import json
from collections import Counter
from pathlib import Path
from retrieval.index import write_json
from retrieval.rejection import RejectionRule


def evaluate(before, after, labels, split, rule):
    assert [r["id"] for r in before] == [r["id"] for r in after] == [r["id"] for r in labels]
    groups={"all":set(r["id"] for r in labels),
            "calibration":set(split["calibration_ids"]),
            "held_out_from_stage3_tuning":set(split["evaluation_ids"])}
    reports={}
    for group,ids in groups.items():
        rows=[(b,a,l) for b,a,l in zip(before,after,labels) if l["id"] in ids]
        report={}
        for name,col,review in [("frozen",0,"prior_review"),("verified",1,"verified_review")]:
            counts=Counter()
            for row in rows:
                answer, label=row[col],row[2]
                present=label["present"]
                found=answer["status"]=="FOUND"
                counts["queries"]+=1
                counts["present"]+=present
                counts["absent"]+=not present
                counts["found_present"]+=present and found
                counts["found_absent"]+=(not present) and found
                counts["not_found_present"]+=present and not found
                counts["not_found_absent"]+=(not present) and not found
                counts["clear_evidence"]+=label[review]=="clear"
                counts["plausible_evidence"]+=label[review]=="plausible"
                counts["wrong_found_present"]+=present and found and label[review]=="miss"
            report[name]=dict(counts)
        report["score_only_gate"]={
            "threshold":rule.min_score,
            "rejected_absent":sum(not l["present"] and b["score"]<rule.min_score for b,a,l in rows),
            "rejected_present":sum(l["present"] and b["score"]<rule.min_score for b,a,l in rows)
        }
        report["previous_clear_lost"]=[l["id"] for b,a,l in rows if l["prior_review"]=="clear" and l["verified_review"]!="clear"]
        report["clear_recovered"]=[l["id"] for b,a,l in rows if l["prior_review"]!="clear" and l["verified_review"]=="clear"]
        reports[group]=report
    return reports


def main():
    p=argparse.ArgumentParser()
    for arg in ("before","after","labels","split","config","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    a=p.parse_args()
    def read(p):return json.loads(p.read_text(encoding="utf-8"))
    r=evaluate(read(a.before),read(a.after),read(a.labels),read(a.split),RejectionRule.from_json(a.config))
    write_json(a.out,r)
    print(json.dumps(r,indent=2))

if __name__=="__main__":
    main()
