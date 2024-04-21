from src.retrieve import reciprocal_rank_fusion
from src.schema import Chunk, Hit, SourceLocation


def _hit(cid, score=1.0, rank_dense=None, rank_bm25=None):
    loc = SourceLocation(doc_id="d", title="t")
    ch = Chunk(chunk_id=cid, text="x", location=loc)
    return Hit(chunk=ch, score=score, rank_dense=rank_dense, rank_bm25=rank_bm25)


def test_rrf_basic():
    a = [_hit("c1", rank_dense=1), _hit("c2", rank_dense=2), _hit("c3", rank_dense=3)]
    b = [_hit("c2", rank_bm25=1), _hit("c4", rank_bm25=2), _hit("c1", rank_bm25=3)]
    fused = reciprocal_rank_fusion([a, b], k=60)
    ids = [h.chunk.chunk_id for h in fused]
    assert ids[0] in {"c1", "c2"}
    # all unique
    assert len(set(ids)) == len(ids)


def test_rrf_handles_empty():
    fused = reciprocal_rank_fusion([], k=60)
    assert fused == []
