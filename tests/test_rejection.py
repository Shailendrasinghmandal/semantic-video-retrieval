import numpy as np

from retrieval.rejection import (
    RejectionRule, query_facets, color_alternatives, score_matrix,
)
from retrieval.regions import fused_scores


def make_features():
    return {
        "score": np.array([.32, .29, .18]),
        "score_drop": np.array([0., .03, .14]),
        "min_facet": np.array([.12, .24, .11]),
        "facet_drop": np.array([.15, .03, .21]),
        "color_conflict": np.array([.06, .01, .01]),
    }


def test_high_similarity_false_match_is_rejected_and_verified_second_wins():
    rule = RejectionRule(.20, .08, .19, .08, .04)
    assert rule.select(make_features()) == 1


def test_all_candidates_fail_returns_none():
    f = make_features()
    f["facet_drop"][:] = .20
    rule = RejectionRule(.20, .08, .19, .08, .04)
    assert rule.select(f) is None


def test_absence_of_color_constraint_is_not_a_penalty():
    assert color_alternatives("a person walking") == []
    assert color_alternatives("a red or blue jacket") == []
    assert "a white coat" in color_alternatives("a yellow coat")
    f = make_features()
    f["color_conflict"][:] = 0
    assert RejectionRule(.2, .08, .19, .08, .0).select(f) == 1


def test_facets_keep_nouns_and_attributes_without_query_ids():
    assert query_facets("Show a cyclist riding across the gym floor.") == [
        "a cyclist riding", "the gym floor"
    ]
    assert query_facets("Find a striped bag beside a blue chair.") == [
        "a striped bag", "a blue chair"
    ]


def test_vectorized_verification_scores_match_original_fusion():
    g=np.array([[1.,0.],[0.,1.],[.6,.8]],dtype=np.float32)
    l=np.array([[[0.,1.],[1.,0.]],[[1.,0.],[.6,.8]]],dtype=np.float32)
    rows=np.array([0,2])
    q=np.array([[1.,0.],[0.,1.]],dtype=np.float32)
    batched=score_matrix(g,l,rows,q)
    for j in range(len(q)):
        scalar,*_=fused_scores(g,l,rows,q[j],.35)
        np.testing.assert_allclose(batched[:,j],scalar,atol=1e-6)


def test_verified_search_persisted_index_found_and_exact_not_found_schema(tmp_path):
    from retrieval.regions import build_region_index
    from retrieval.rejection import search_verified_index
    from test_retrieval import FakeEncoder, make_clip
    videos=tmp_path/"private-clips"
    videos.mkdir()
    make_clip(videos/"new-name.mp4","red","red")
    idx=tmp_path/"index"
    build_region_index(videos,idx,FakeEncoder(),fps=2,batch_size=4)
    videos.rename(tmp_path/"hidden")
    results, metrics=search_verified_index(
        idx,[{"id":7,"text":"a red object"},{"id":"unknown","text":"a blue object"}],
        FakeEncoder(),RejectionRule(.80,None,None,None,None))
    assert results[0]["status"]=="FOUND"
    assert results[0]["video_id"]=="new-name"
    assert results[1]=={"id":"unknown","status":"NOT_FOUND"}
    assert metrics["diagnostics"][1]["frames_passing_all_gates"]==0
