from src.utils import normalize_text, split_sentences, hash_id, approx_token_count


def test_normalize_text_collapses_whitespace():
    s = "hello   world\r\n\r\nfoo"
    assert normalize_text(s) == "hello world\n\nfoo"


def test_split_sentences_basic():
    text = "First sentence. Second sentence! Third one?"
    out = split_sentences(text)
    assert len(out) == 3
    assert out[0] == "First sentence."


def test_hash_id_stable():
    a = hash_id("doc", "1", "200")
    b = hash_id("doc", "1", "200")
    c = hash_id("doc", "1", "201")
    assert a == b
    assert a != c
    assert len(a) == 16


def test_approx_token_count():
    assert approx_token_count("") == 0
    assert approx_token_count("hello") >= 1
