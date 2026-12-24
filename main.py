"""Checkpoint CLI. Run from the repository root."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from retrieval.contact import contact_sheet
from retrieval.encoder import ClipEncoder
from retrieval.index import build_index, read_queries, search_index, write_json
from retrieval.regions import build_region_index, search_region_index, clear_regions, CONSERVATIVE_WEIGHT
from retrieval.rejection import RejectionRule, search_verified_index
from retrieval.temporal import search_temporal_index
from retrieval.cache import CachedTextEncoder


def main():
    parser = argparse.ArgumentParser(description="Zero-shot semantic video retrieval")
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="Encode and persist sampled video frames")
    index.add_argument("--videos", type=Path, required=True)
    index.add_argument("--out", type=Path, required=True)
    index.add_argument("--fps", type=float, default=2.0)
    index.add_argument("--batch-size", type=int, default=16)
    index.add_argument("--mode", choices=("baseline", "regional"), default="regional")
    index.add_argument("--region-stride", type=int, default=2)
    index.add_argument("--region-batch-size", type=int, default=24)
    index.add_argument("--base-index", type=Path, help="Optional existing global index for the same unchanged footage")
    search = commands.add_parser("search", help="Search stored frame embeddings")
    search.add_argument("--index", type=Path, required=True)
    search.add_argument("--queries", type=Path, required=True)
    search.add_argument("--out", type=Path, required=True)
    search.add_argument("--metrics", type=Path)
    search.add_argument("--mode", choices=("auto", "baseline", "regional", "verified", "temporal"), default="auto")
    search.add_argument("--region-weight", type=float)
    search.add_argument("--prompt-mode", choices=("raw", "ensemble"), default="ensemble")
    search.add_argument("--rejection-config", type=Path, default=Path(__file__).resolve().parent / "rejection_config.json")
    search.add_argument("--no-text-cache", action="store_true", help="Disable bounded in-process text embedding cache")
    for command in (index, search):
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        command.add_argument("--threads", type=int, default=4)
    sheet = commands.add_parser("contact-sheet", help="Render visual evidence for answers")
    sheet.add_argument("--videos", type=Path, required=True)
    sheet.add_argument("--queries", type=Path, required=True)
    sheet.add_argument("--answers", type=Path, required=True)
    sheet.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "contact-sheet":
        contact_sheet(args.videos, read_queries(args.queries),
                      json.loads(args.answers.read_text(encoding="utf-8")), args.out)
        print(f"Contact sheet: {args.out}")
        return

    started = perf_counter()
    encoder = ClipEncoder(args.device, args.threads)
    print(f"Model ready on {encoder.device} in {perf_counter() - started:.2f}s", flush=True)
    if args.command == "index":
        if args.mode == "baseline":
            if args.base_index is not None:
                parser.error("--base-index is only valid for regional indexing")
            clear_regions(args.out)
            metrics = build_index(args.videos, args.out, encoder, args.fps, args.batch_size)
        else:
            metrics = build_region_index(args.videos, args.out, encoder, args.fps,
                                         args.batch_size, args.region_stride,
                                         args.region_batch_size, args.base_index)
    else:
        queries = read_queries(args.queries)
        use_regions = args.mode in ("regional", "verified", "temporal") or (
            args.mode == "auto" and (args.index / "regions.json").is_file()
        )
        if use_regions and args.mode in ("auto", "verified", "temporal"):
            if args.prompt_mode != "ensemble" or args.region_weight not in (None, CONSERVATIVE_WEIGHT):
                parser.error("Verified mode uses the calibrated ensemble and region weight 0.35; use --mode regional for ablations")
            rule = RejectionRule.from_json(args.rejection_config)
            if args.mode == "verified":
                results, metrics = search_verified_index(args.index, queries, encoder, rule)
            else:
                if not args.no_text_cache:
                    encoder = CachedTextEncoder(encoder)
                results, metrics = search_temporal_index(args.index, queries, encoder, rule)
        elif use_regions:
            results, metrics = search_region_index(args.index, queries, encoder, args.region_weight, args.prompt_mode)
        else:
            if args.region_weight is not None:
                parser.error("--region-weight requires a regional index")
            results, metrics = search_index(args.index, queries, encoder)
        write_json(args.out, results)
        write_json(args.metrics or args.out.with_name("search_metrics.json"), metrics)
        print(json.dumps(results, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
