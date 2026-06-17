import pytest

from streamrag.corpus import Doc, WebCorpus
from streamrag.tools import WebTool


def make_corpus() -> WebCorpus:
    return WebCorpus([
        Doc("a#0", "a", "music", "Calvin Harris Top Singles", "u1",
            "Calvin Harris Top Singles. calvin harris number one hits biggest uk singles"),
        Doc("b#0", "b", "music", "Chainsmokers Number One Dance Hits", "u2",
            "Chainsmokers Number One Dance Hits. the chainsmokers most number one dance electronic hits"),
        Doc("c#0", "c", "open", "Tiger Shark Wikipedia", "u3",
            "Tiger Shark Wikipedia. the tiger shark grows to 7.5 meters in length"),
    ])


def test_retrieval_tracks_query():
    c = make_corpus()
    assert c.search("tiger shark length", 5)[0].doc.page_name.startswith("Tiger Shark")
    # Locked-in query (only first entity) pulls the Calvin-Harris doc, not Chainsmokers.
    assert c.search("calvin harris number one hits", 5)[0].doc.interaction_id == "a"


def test_dedupe_by_url():
    # Same page twice (same url) + distractors so the shared term keeps positive IDF
    # (BM25 gives a term in >half the docs negative IDF; the real 13.5k pool avoids this).
    docs = [
        Doc("x#0", "x", "open", "Dup", "dupurl", "axolotl care guide and habitat"),
        Doc("x#1", "x", "open", "Dup", "dupurl", "axolotl care guide and habitat"),
        Doc("d1", "d1", "music", "D1", "u1", "calvin harris music singles"),
        Doc("d2", "d2", "open", "D2", "u2", "tiger shark biology facts"),
        Doc("d3", "d3", "finance", "D3", "u3", "stock market finance news"),
    ]
    hits = WebCorpus(docs).search("axolotl", 5)
    assert len(hits) == 1 and hits[0].doc.page_url == "dupurl"


def test_empty_query_returns_nothing():
    assert make_corpus().search("   ", 5) == []


@pytest.mark.asyncio
async def test_webtool_run_returns_rendered_results():
    tool = WebTool(make_corpus(), top_k=2, time_scale=0.0)
    res = await tool.run("tiger shark length")
    assert res.source == "web" and res.hits
    assert "tiger" in res.render().lower()
