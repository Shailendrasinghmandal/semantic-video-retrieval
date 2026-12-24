from pathlib import Path
import json

import av
import numpy as np
import pytest
from PIL import Image

from retrieval.encoder import normalize, letterbox
from retrieval.index import build_index, load_index, rank_frame, read_queries, search_index
from retrieval.video import list_videos, sample_video, nearest_frames
from retrieval.contact import contact_sheet


class FakeEncoder:
    identity = {"model_id": "test-only", "preprocessing": "rgb"}
    device = "cpu"
    device_name = "test"

    def encode_images(self, images):
        # Real pixels converted into simple red/blue vectors; no ML weights.
        values = []
        for image in images:
            rgb = np.asarray(image).mean(axis=(0, 1))
            values.append([rgb[0] + 0.01, rgb[2] + 0.01])
        return normalize(np.asarray(values))

    def encode_text(self, texts):
        return np.asarray([[1., 0.] if "red" in t else [0., 1.] for t in texts],
                          dtype=np.float32)


def make_clip(path, first, second):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(20):
            image = Image.new("RGB", (64, 48), first if i < 10 else second)
            for packet in stream.encode(av.VideoFrame.from_image(image)):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_rank():
    matrix = normalize(np.array([[3., 0.], [0., 7.], [-4., 0.]]))
    assert rank_frame(matrix, np.array([0., 2.])) == (1, 1.0)
    assert rank_frame(matrix, np.array([9., 0.])) == (0, 1.0)
    with pytest.raises(ValueError):
        rank_frame(matrix, np.zeros(2))


def test_video_pts_and_nearest(tmp_path):
    clip = tmp_path / "some-clip.mp4"
    make_clip(clip, "red", "blue")
    samples = list(sample_video(clip, 2.0))
    assert [s.time_s for s in samples] == pytest.approx([0., .5, 1., 1.5])
    assert {s.video_id for s in samples} == {"some-clip"}
    # Requested timestamp should return the sampled frame color.
    pixels = np.asarray(nearest_frames(clip, [1.5])[1.5]).mean(axis=(0, 1))
    assert pixels[2] > pixels[0]


def test_index_and_search_different_paths(tmp_path):
    videos = tmp_path / "unseen"
    videos.mkdir()
    make_clip(videos / "clip-X.mp4", "red", "red")
    make_clip(videos / "clip-Y.mp4", "blue", "blue")
    index = tmp_path / "stored"
    encoder = FakeEncoder()
    metrics = build_index(videos, index, encoder, fps=2.0, batch_size=3)
    assert metrics["frames_processed"] == 8
    metadata, vectors = load_index(index, FakeEncoder())
    assert vectors.shape == (8, 2)
    assert len(metadata["frames"]) == 8

    queries_file = tmp_path / "custom.json"
    queries_file.write_text(json.dumps([
        {"id": "query-blue", "text": "something blue"},
        {"id": 17, "text": "something red"},
    ]))
    queries = read_queries(queries_file)
    # Hide all footage: search must work with only saved vectors and text.
    hidden = tmp_path / "hidden"
    videos.rename(hidden)
    results, search_metrics = search_index(index, queries, FakeEncoder())
    assert [r["id"] for r in results] == ["query-blue", 17]
    assert [r["video_id"] for r in results] == ["clip-Y", "clip-X"]
    assert all(r["status"] == "FOUND" for r in results)
    assert search_metrics["query_count"] == 2
    hidden.rename(videos)
    sheet = tmp_path / "evidence.jpg"
    contact_sheet(videos, queries, results, sheet)
    with Image.open(sheet) as image:
        assert image.width > 100 and image.height > 100


def test_validate_queries_and_videos(tmp_path):
    p = tmp_path / "q.json"
    p.write_text('[{"id":"x","text":"  "}]')
    with pytest.raises(ValueError):
        read_queries(p)
    p.write_text('[{"id":"x","text":"x"},{"id":"x","text":"y"}]')
    with pytest.raises(ValueError):
        read_queries(p)
    with pytest.raises(ValueError):
        list_videos(tmp_path)


def test_letterbox_preserves_both_horizontal_edges():
    image = Image.new("RGB", (400, 200), "red")
    image.paste((0, 0, 255), (350, 0, 400, 200))
    out = letterbox(image)
    assert out.size == (224, 224)
    assert out.getpixel((0, 112))[0] > 200
    assert out.getpixel((223, 112))[2] > 200
