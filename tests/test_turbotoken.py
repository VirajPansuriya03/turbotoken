import random

import pytest

from turbotoken import Tokenizer

CORPUS = "low lower lowest new newer newest wide wider widest\n" * 20


@pytest.fixture(scope="module")
def tok():
    return Tokenizer.train(CORPUS, 300)


def reference_encode(text, merges):
    """Slow, obvious BPE used to check the C++ heap implementation."""
    ranks = {tuple(pair): 256 + i for i, pair in enumerate(merges)}
    data, chunks, start = text.encode(), [], 0
    space = b" \n\t\r"
    for i in range(1, len(data)):
        if data[i] in space and data[i - 1] not in space:
            chunks.append(data[start:i])
            start = i
    chunks.append(data[start:])
    out = []
    for chunk in chunks:
        ids = list(chunk)
        while True:
            found = [
                (ranks[p], i) for i, p in enumerate(zip(ids, ids[1:], strict=False)) if p in ranks
            ]
            if not found:
                break
            merged, i = min(found)
            ids[i : i + 2] = [merged]
        out += ids
    return out


@pytest.mark.parametrize("text", ["", " ", "lowest newest", "naïve café 你好 🚀", "a\n\n\tb  "])
def test_round_trip(tok, text):
    assert tok.decode(tok.encode(text)) == text


def test_matches_reference_on_random_text(tok):
    rng = random.Random(7)
    for _ in range(300):
        text = "".join(rng.choices("lowernstid \n", k=rng.randint(1, 80)))
        assert tok.encode(text) == reference_encode(text, tok.merges)


def test_training_compresses_and_is_deterministic(tok):
    assert len(tok.encode(CORPUS)) < len(CORPUS) / 2
    assert Tokenizer.train(CORPUS, 300).merges == tok.merges


def test_rebuild_from_merges(tok):
    assert Tokenizer(tok.merges).encode("newest lowest") == tok.encode("newest lowest")


@pytest.mark.parametrize("threads", [0, 1, 4])
def test_batch_matches_single(tok, threads):
    texts = ["low", "", "wider newest", "x" * 1000]
    assert tok.encode_batch(texts, threads) == [tok.encode(t) for t in texts]
    assert tok.encode_batch([], threads) == []


def test_invalid_input(tok):
    with pytest.raises(ValueError):
        Tokenizer.train("text", 10)
    with pytest.raises(ValueError):
        Tokenizer([(999, 1)])
    with pytest.raises(IndexError):
        tok.decode([10**6])
