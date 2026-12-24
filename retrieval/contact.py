"""Create the required answer evidence sheet without storing source videos."""
from __future__ import annotations

from collections import defaultdict
import textwrap
from PIL import Image, ImageDraw, ImageFont, ImageOps
from .video import list_videos, nearest_frames


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def contact_sheet(videos, queries, results, out):
    ids = {q["id"]: q["text"] for q in queries}
    paths = {p.stem: p for p in list_videos(videos)}
    by_clip = defaultdict(list)
    for result in results:
        if result["status"] == "FOUND":
            by_clip[result["video_id"]].append(result["time_s"])
    images = {clip: nearest_frames(paths[clip], ts) for clip, ts in by_clip.items()}
    # A single wide column retains small-object detail for reviewer zooming.
    width, photo_h, header_h, gap, margin = 1280, 650, 106, 20, 24
    row_h = header_h + photo_h + gap
    sheet = Image.new("RGB", (width + 2 * margin, max(100, margin * 2 + row_h * len(results))), "#f1f5f9")
    draw = ImageDraw.Draw(sheet)
    for i, result in enumerate(results):
        y = margin + i * row_h
        draw.rectangle((margin, y, margin + width, y + header_h + photo_h), fill="#ffffff")
        title = f"{result['id']}  |  {result['status']}"
        if result["status"] == "FOUND":
            title += f"  |  {result['video_id']}  |  {result['time_s']:.3f} s  |  cosine {result['score']:.4f}"
        draw.text((margin + 14, y + 10), title, fill="#0f172a", font=font(27))
        for j, line in enumerate(textwrap.wrap(ids[result["id"]], width=95)[:2]):
            draw.text((margin + 14, y + 48 + 25 * j), line, fill="#334155", font=font(23))
        if result["status"] == "FOUND":
            image = images[result["video_id"]][result["time_s"]]
            thumb = ImageOps.pad(image, (width, photo_h), method=Image.Resampling.LANCZOS, color="#111827")
            sheet.paste(thumb, (margin, y + header_h))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90)
