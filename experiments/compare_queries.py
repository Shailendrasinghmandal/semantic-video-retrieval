"""Inspect score sensitivity to wording on any already-built index.

Run from repo root using python -m experiments.compare_queries.
This diagnostic never modifies baseline answers.
"""
import argparse
import json
from pathlib import Path

from retrieval.encoder import ClipEncoder
from retrieval.index import load_index, rank_frame, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--texts", type=Path, required=True, help="JSON array of query strings")
    parser.add_argument("--inspect", nargs="*", default=[], metavar="VIDEO:TIME")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    texts = json.loads(args.texts.read_text(encoding="utf-8"))
    if not isinstance(texts, list) or not all(isinstance(t, str) and t.strip() for t in texts):
        raise ValueError("Expected a JSON array of nonempty query strings")
    targets = set()
    for spec in args.inspect:
        clip, ts = spec.rsplit(":", 1)
        targets.add((clip, float(ts)))
    encoder = ClipEncoder(args.device, args.threads)
    metadata, vectors = load_index(args.index, encoder)
    rows = metadata["frames"]
    chosen = [j for j, row in enumerate(rows)
              if (row["video_id"], row["time_s"]) in targets]
    if len(chosen) != len(targets):
        raise ValueError("Every requested inspection timestamp must exist in index")
    results = []
    for text, query in zip(texts, encoder.encode_text(texts)):
        i, score = rank_frame(vectors, query)
        scores = vectors @ query
        results.append({
            "text": text,
            "top_frame": {**rows[i], "score": round(score, 6)},
            "inspection_scores": [
                {**rows[j], "score": round(float(scores[j]), 6)} for j in chosen
            ],
        })
    write_json(args.out, results)


if __name__ == "__main__":
    main()
