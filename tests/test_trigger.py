from streamrag.trigger import parse_web_trigger


def test_no_query_variants_return_none():
    for raw in ["NO_QUERY", "*NO_QUERY*", " no_query ", '"NO_QUERY"', "```NO_QUERY```", "NO_QUERY\n"]:
        assert parse_web_trigger(raw) is None, raw


def test_real_query_passthrough_strips_wrappers():
    assert parse_web_trigger('"calvin harris number one hits"') == "calvin harris number one hits"
    assert parse_web_trigger("tiger shark length") == "tiger shark length"


def test_empty_is_none():
    assert parse_web_trigger("   ") is None
    assert parse_web_trigger("") is None
