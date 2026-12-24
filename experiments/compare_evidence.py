"""Make side-by-side top-1 evidence sheets for arbitrary two answer sets."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import textwrap

from PIL import Image, ImageDraw, ImageOps
from retrieval.contact import font
from retrieval.index import read_queries
from retrieval.video import list_videos, nearest_frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--rows-per-sheet", type=int, default=5)
    parser.add_argument("--before-label", default="FROZEN BASELINE")
    parser.add_argument("--after-label", default="REGIONAL")
    args = parser.parse_args()
    if args.rows_per_sheet < 1:
        raise ValueError("rows-per-sheet must be positive")
    queries = read_queries(args.queries)
    before = json.loads(args.before.read_text(encoding="utf-8"))
    after = json.loads(args.after.read_text(encoding="utf-8"))
    ids = [q["id"] for q in queries]
    if [r["id"] for r in before] != ids or [r["id"] for r in after] != ids:
        raise ValueError("Before/after answer IDs must match input order")
    paths = {p.stem: p for p in list_videos(args.videos)}
    targets = defaultdict(list)
    for result in before + after:
        if result["status"] == "FOUND":
            targets[result["video_id"]].append(result["time_s"])
    frames = {clip: nearest_frames(paths[clip], times) for clip, times in targets.items()}

    width, photo_h, header_h, gap, margin = 1120, 630, 120, 18, 24
    whole_width = 2 * width + 3 * margin
    row_h = header_h + photo_h + gap
    args.out.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(queries), args.rows_per_sheet):
        stop = min(start + args.rows_per_sheet, len(queries))
        sheet = Image.new("RGB", (whole_width, 2 * margin + row_h * (stop-start)), "#edf2f7")
        draw = ImageDraw.Draw(sheet)
        for i in range(start, stop):
            y = margin + (i-start) * row_h
            draw.rectangle((margin, y, whole_width-margin, y+header_h+photo_h), fill="white")
            query = f"{queries[i]['id']} | {queries[i]['text']}"
            for j, line in enumerate(textwrap.wrap(query, width=117)):
                draw.text((margin+12, y+8+34*j), line, font=font(27), fill="#17263a")
            for column, (label, result) in enumerate(((args.before_label, before[i]), (args.after_label, after[i]))):
                x = margin + column * (width + margin)
                title = f"{label}: {result['status']}"
                if result["status"] == "FOUND":
                    title += f" | {result['video_id']} | {result['time_s']:.3f}s | score {result['score']:.4f}"
                draw.text((x+10, y+78), title, font=font(25), fill="#1e3a5f")
                if result["status"] == "FOUND":
                    frame = frames[result["video_id"]][result["time_s"]]
                    thumb = ImageOps.pad(frame, (width, photo_h), method=Image.Resampling.LANCZOS,
                                         color="#151c29")
                    sheet.paste(thumb, (x, y+header_h))
                else:
                    draw.rectangle((x, y+header_h, x+width, y+header_h+photo_h), fill="#e1e7ee")
                    draw.text((x+35, y+header_h+photo_h//2),
                              "No evidence frame returned", font=font(31), fill="#465363")
        dest = args.out / f"comparison_{start+1:02d}-{stop:02d}.jpg"
        sheet.save(dest, quality=90)
        print(f"Saved {dest}")


if __name__ == "__main__":
    main()
