"""Tests for the localized-detail failure; independent of pretrained weights."""
import numpy as np
import pytest
from PIL import Image

from retrieval.encoder import normalize
from retrieval.index import build_index, load_index
from retrieval.regions import (BOXES, crop_regions, fused_scores,
                               build_region_index, load_regions, search_region_index)
from test_retrieval import FakeEncoder, make_clip


def test_small_target_boost_and_exact_frame_alignment():
    # Frame 0 contains a salient distractor; frame 2 contains the intended
    # small detail. A strong crop on frame 2 must boost only that timestamp.
    # The original whole-frame rank is 0, as in the observed Q11 failure.
    globals_ = normalize(np.array([[.35, .93675], [.25, .96825],
                                   [.22, .97550]], dtype=np.float32))
    local = normalize(np.array([[[.10, .99499], [.15, .98869]],
                                [[.80, .60], [.20, .97980]]], dtype=np.float32))
    query = np.array([1., 0.], dtype=np.float32)
    rows = np.array([0, 2], dtype=np.int64)
    scores, original, best_local, best_view = fused_scores(globals_, local, rows, query)
    assert int(np.argmax(original)) == 0
    assert int(np.argmax(scores)) == 2
    assert scores[0] == pytest.approx(original[0])  # weak crops cannot penalize
    assert scores[1] == pytest.approx(original[1])  # no crop at that timestamp
    assert scores[2] == pytest.approx(original[2] + .65 * (best_local[1] - original[2]))
    assert best_view[1] == 0
    with pytest.raises(ValueError):
        fused_scores(globals_, local, rows, query, weight=1.1)


def test_crops_cover_image_edges_and_center():
    source = Image.new("RGB", (100, 60), "white")
    crops = crop_regions(source)
    assert len(crops) == len(BOXES) == 6
    assert all(w > 0 and h > 0 and w < 100 and h < 60 for w, h in [im.size for im in crops])
    # Every source pixel must be covered by at least one uniform crop.
    for y in range(60):
        for x in range(100):
            assert any(round(x1 * 100) <= x < round(x2 * 100)
                       and round(y1 * 60) <= y < round(y2 * 60)
                       for x1, y1, x2, y2 in BOXES)


def test_regional_index_roundtrip_and_exact_reuse(tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    make_clip(videos / "other-a.mp4", "red", "red")
    make_clip(videos / "other-b.mp4", "blue", "blue")
    baseline = tmp_path / "baseline"
    regional = tmp_path / "regional"
    enc = FakeEncoder()
    build_index(videos, baseline, enc, fps=2, batch_size=3)
    metrics = build_region_index(videos, regional, enc, fps=2, batch_size=3,
                                 region_stride=2, region_batch_size=5, base_index=baseline)
    assert metrics["global_frames"] == 8
    assert metrics["regional_frames"] == 4
    assert metrics["crop_embeddings"] == 24
    assert (baseline / "embeddings.npy").read_bytes() == (regional / "embeddings.npy").read_bytes()
    metadata, vectors = load_index(regional, FakeEncoder())
    _, local, rows = load_regions(regional, metadata, vectors)
    assert local.shape == (4, 6, 2)
    assert rows.tolist() == [0, 2, 4, 6]
    videos.rename(tmp_path / "hidden")
    results, search_metrics = search_region_index(regional, [{"id":"test", "text":"blue"}], FakeEncoder())
    assert results[0]["id"] == "test" and results[0]["video_id"] == "other-b"
    assert search_metrics["crop_embeddings"] == 24
    # Corrupted/out-of-order frame mapping must not be accepted.
    np.save(regional / "region_rows.npy", np.array([0, 0, 4, 6], dtype=np.int64))
    with pytest.raises(ValueError, match="alignment"):
        load_regions(regional, metadata, vectors)


def test_regional_index_builds_global_without_reuse(tmp_path):
    videos = tmp_path / "clips"
    videos.mkdir()
    make_clip(videos / "new-id.mp4", "blue", "red")
    out = tmp_path / "out"
    metrics = build_region_index(videos, out, FakeEncoder(), fps=2, batch_size=3,
                                 region_stride=2, region_batch_size=5)
    assert metrics["global_frames"] == 4
    assert metrics["crop_embeddings"] == 12
    assert metrics["baseline_reused"] is False
    results, _ = search_region_index(out, [{"id":3, "text":"red"}], FakeEncoder())
    assert results[0]["video_id"] == "new-id"
    assert results[0]["time_s"] >= 1.0


def test_caption_prompt_preserves_description_and_ensembles():
    from retrieval.prompts import caption_text, encode_query
    text = "Show a person in green shoes bending over a bag on the floor."
    assert caption_text(text) == "a person in green shoes bending over a bag on the floor."
    assert caption_text("A person resting on a bench.") == "A person resting on a bench."
    assert caption_text("Show me a blue bicycle.") == "a blue bicycle."
    class TextOnly:
        def encode_text(self, texts):
            assert texts == [text, caption_text(text)]
            return np.array([[1.,0.],[0.,1.]], dtype=np.float32)
    assert encode_query(TextOnly(), text) == pytest.approx([2**-.5, 2**-.5])
