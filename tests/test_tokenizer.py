from handmade.tokenizer import BPETokenizer

TEXT = "the cat sat on the mat, the cat ate the rat\n    x_1 = 42\n" * 20


def test_round_trip_on_unseen_and_non_english_text():
    tok = BPETokenizer.train(TEXT, 300)
    for text in (TEXT, "naïve café 你好 🙂\t\r\n  __init__ == 3.14", ""):
        assert tok.decode(tok.encode(text)) == text


def test_merges_compress_and_are_repeatable():
    a, b = BPETokenizer.train(TEXT, 300), BPETokenizer.train(TEXT, 300)
    assert a.merges == b.merges
    assert len(a.encode(TEXT)) < len(TEXT.encode()) / 2


def test_save_and_load(tmp_path):
    tok = BPETokenizer.train(TEXT, 290)
    tok.save(tmp_path / "t.json")
    assert BPETokenizer.load(tmp_path / "t.json").encode(TEXT) == tok.encode(TEXT)
