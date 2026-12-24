import numpy as np
import pytest

from retrieval.temporal import parse_temporal, TemporalQuery, ordered_support, temporal_rank
from retrieval.cache import CachedTextEncoder
from test_retrieval import FakeEncoder


def test_order_parsing_prefix_and_suffix():
    p=parse_temporal("After opening a box, show a person standing beside it.")
    assert p.relation=="after"
    assert p.anchors==("a person opening a box",)
    assert p.target=="a person standing beside it"
    q=parse_temporal("Show the cart moving before a worker appears.")
    assert q.target=="the cart moving" and q.anchors==("a worker",)
    assert q.relation=="before" and q.require_anchor_change
    assert parse_temporal("Find an empty chair.") is None


def test_absence_coordination_and_context_resolution():
    p=parse_temporal("Show a worker crossing the lot after the cart and truck are gone.")
    assert p.anchors==("the cart","truck")
    assert p.require_anchor_change
    q=parse_temporal("Show someone walking toward the doorway after a person has arrived there.")
    assert q.anchors==("a person at the doorway",)
    assert not q.require_anchor_change


def test_strict_order_and_target_not_anchor():
    t=np.array([0.,.5,1.,2.,3.])
    a=np.array([.1,.9,.1,.1,.2],dtype=np.float32)
    past,rows=ordered_support(t,a,"after",gap=1)
    assert rows.tolist()==[-1,-1,0,1,1]
    assert past[3]==pytest.approx(.9)
    future,rows=ordered_support(t,a,"before",gap=1)
    assert rows.tolist()==[4,4,4,4,-1]
    assert np.isneginf(future[-1])


def test_no_cross_video_support_and_returns_target_timestamp():
    frames=[{"video_id":"a","time_s":t} for t in (0.,1.,2.)]+[
        {"video_id":"b","time_s":t} for t in (0.,1.,2.)]
    # Highest target in clip b has no earlier anchor in its own sequence.
    target=np.array([.3,.4,.8,.3,.4,.95],dtype=np.float32)
    anchors=np.array([[.9],[.2],[.1],[.1],[.1],[.1]],dtype=np.float32)
    plan=TemporalQuery("person standing","after",("person sitting",))
    i,_,keep,arows,*_=temporal_rank(frames,target,anchors,plan,.2,.30)
    assert i==2 and arows[i,0] == 0


def test_both_anchors_required_and_state_change():
    frames=[{"video_id":"x","time_s":t} for t in (0.,1.,2.,3.)]
    target=np.array([.1,.2,.7,.9],dtype=np.float32)
    plan=TemporalQuery("worker","after",("cart","truck"),True)
    anchors=np.array([[.9,.1],[.1,.8],[.2,.2],[.9,.2]],dtype=np.float32)
    i,_,keep,rows,*_=temporal_rank(frames,target,anchors,plan,.2,.30)
    # At 3s the first anchor is still present, so 2s wins.
    assert i==2 and rows[i].tolist()==[0,1]
    anchors[:,1]=.1
    i,*_=temporal_rank(frames,target,anchors,plan,.2,.30)
    assert i is None


def test_cache_exact_text_batches_no_answer_cache_mutation_and_eviction():
    class Counting(FakeEncoder):
        def __init__(self):self.calls=0
        def encode_text(self,texts):
            self.calls+=1
            return super().encode_text(texts)
    base=Counting()
    c=CachedTextEncoder(base,max_entries=2,max_bytes=48)
    vec=c.encode_text(["red","blue"])
    expected=vec.copy()
    vec[:]=99
    np.testing.assert_array_equal(c.encode_text(["red","blue"]),expected)
    assert base.calls==1
    c.encode_text(["blue","red"])
    c.encode_text(["red"])
    assert c.cache_info()["evictions"]==1
    c.encode_text(["red","blue"])
    assert base.calls==4
    c.clear()
    assert c.cache_info()["entries"]==0


def test_new_order_queries_search_saved_index_and_cache_parity(tmp_path):
    from retrieval.regions import build_region_index
    from retrieval.rejection import RejectionRule
    from retrieval.temporal import search_temporal_index
    from test_retrieval import make_clip
    clips=tmp_path/"input"
    clips.mkdir()
    make_clip(clips/"first.mp4","red","blue")
    make_clip(clips/"second.mp4","blue","red")
    index=tmp_path/"index"
    build_region_index(clips,index,FakeEncoder(),fps=2,batch_size=4)
    clips.rename(tmp_path/"not_available")
    q=[{"id":"other-a","text":"Show blue after red."},
       {"id":123,"text":"Show blue before red."}]
    rule=RejectionRule(.2,.1,.2,.1,.1,.1)
    expected,_=search_temporal_index(index,q,FakeEncoder(),rule)
    assert [r["video_id"] for r in expected]==["first","second"]
    assert expected[0]["time_s"]>=1 and expected[1]["time_s"]<1
    cache=CachedTextEncoder(FakeEncoder())
    cached,metric=search_temporal_index(index,q+q,cache,rule)
    assert cached==expected+expected
    assert metric["text_cache"]["hits"]>=2
