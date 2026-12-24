"""Three measured full-list passes after one complete full-list warm-up.

Run each mode in its own process with the same index, device and threads.
Cold start includes model creation, index loading/validation, one internal
kernel warm-up, and first query's full result. Model download excluded when
weights are already on disk. Only per-query retrieval timings are used for
warm latency. The same repeated inputs are deliberately used in each mode.
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
import platform

import numpy as np
from retrieval.encoder import ClipEncoder
from retrieval.index import read_queries, write_json
from retrieval.regions import REGION_FILES
from retrieval.rejection import RejectionRule, search_verified_index
from retrieval.temporal import search_temporal_index
from retrieval.cache import CachedTextEncoder


def stats(vs):
    return {"median_ms":round(float(np.median(vs)),3),
            "p95_ms":round(float(np.percentile(vs,95)),3),
            "mean_ms":round(float(np.mean(vs)),3)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--index",type=Path,required=True)
    p.add_argument("--queries",type=Path,required=True)
    p.add_argument("--config",type=Path,default=Path("rejection_config.json"))
    p.add_argument("--mode",choices=("previous","temporal-uncached","temporal-cached"),required=True)
    p.add_argument("--out",type=Path,required=True,help="Measurements JSON")
    p.add_argument("--answers",type=Path,required=True)
    p.add_argument("--threads",type=int,default=6)
    p.add_argument("--passes",type=int,default=3)
    # Benchmark uses CPU for all measured modes: Stage 3's frozen function
    # cannot be altered just to add GPU timers.
    a=p.parse_args()
    if a.passes<3: p.error("At least three measured passes required")
    queries=read_queries(a.queries)
    if not queries: p.error("Benchmark requires nonempty queries")
    rule=RejectionRule.from_json(a.config)
    run=search_verified_index if a.mode=="previous" else search_temporal_index
    cold_start=perf_counter()
    enc=ClipEncoder("cpu",a.threads)
    model_ready=perf_counter()
    if a.mode=="temporal-cached":
        enc=CachedTextEncoder(enc)
    first,cold=run(a.index,queries[:1],enc,rule)
    cold_end=perf_counter()
    if hasattr(enc,"clear"):
        enc.clear()  # first-query probe must not prime the full-list warm-up
    print(f"{a.mode}: cold start {(cold_end-cold_start):.3f}s; starting 1+{a.passes} full passes",flush=True)
    n=len(queries)
    t0=perf_counter()
    results,metrics=run(a.index,queries*(a.passes+1),enc,rule)
    wall=perf_counter()-t0
    lat=metrics["warm_query_latency_ms"]
    assert len(lat)==n*(a.passes+1)
    answer=results[n:2*n]
    for pass_i in range(a.passes+1):
        # Compare repeated output including rounded scores, not just IDs.
        assert results[pass_i*n:(pass_i+1)*n]==answer, "Nondeterministic repeated answer"
    ids=[q["id"] for q in queries]
    pass_results=[]
    for pass_i in range(1,a.passes+1):
        times=lat[n*pass_i:n*(pass_i+1)]
        pass_results.append({"pass":pass_i,**stats(times),
            "query_latency_ms":[{"id":qid,"latency_ms":v} for qid,v in zip(ids,times)]})
    index_metric=json.loads((a.index/"regional_index_metrics.json").read_text())
    index_files=("embeddings.npy","metadata.json",*REGION_FILES)
    report={
        "mode":a.mode,"device":"cpu","torch_threads":a.threads,
        "platform":platform.platform(),"python":platform.python_version(),
        "openblas_threads":os.environ.get("OPENBLAS_NUM_THREADS"),
        "omp_threads":os.environ.get("OMP_NUM_THREADS"),
        "index_frames":metrics["index_frames"],"crop_embeddings":metrics["crop_embeddings"],
        "index_bytes":sum((a.index/f).stat().st_size for f in index_files),
        "index_build_time_s":index_metric["combined_indexing_time_s"],
        "index_resolution":224,"global_sample_fps":index_metric["global_sample_fps"],
        "queries_per_pass":n,"warmup_passes":1,"measured_passes":a.passes,
        "cold_start_s":round(cold_end-cold_start,4),
        "model_load_s":round(model_ready-cold_start,4),
        "cold_first_query_ms":cold["warm_query_latency_ms"][0],
        "cold_first_id":queries[0]["id"],
        "warmup_pass":{**stats(lat[:n]),
            "query_latency_ms":[{"id":qid,"latency_ms":v} for qid,v in zip(ids,lat[:n])]},
        "warm":stats(lat[n:]),"passes":pass_results,
        "complete_four_pass_wall_s":round(wall,4),
        "cache":metrics.get("text_cache",{"enabled":False}),
        "timing_scope":"Per query includes all text encoding or cache lookup, exact similarity retrieval, verification and temporal reasoning where applicable. Model/index loading and JSON writing excluded. Cold start includes model load, index validation, internal dummy warm-up and first query. Cached mode clears the text cache after cold probe; full-list warm-up populates it; no answers/scores/frames cached.",
        "answer_determinism_all_passes":True,
        "diagnostics":metrics["diagnostics"][n:2*n],
    }
    write_json(a.answers,answer)
    write_json(a.out,report)
    print(json.dumps({k:report[k] for k in ("mode","cold_start_s","warm","cache")},indent=2),flush=True)

if __name__=="__main__":
    main()
