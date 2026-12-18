import ollama
import pytest

from q import bench


def test_parse_letter_and_number():
    assert bench.parse_letter("The answer is (C).") == "C"
    assert bench.parse_number("So 3 + 4 = 7.\nAnswer: 1,250") == "1250"


def test_aborted_reply_counts_as_wrong(monkeypatch):
    def boom(*_a, **_k):
        raise ollama.ResponseError("prediction aborted, token repeat limit reached", 500)

    monkeypatch.setattr(bench, "_chat", boom)
    reply = bench._answer("m", "q", 8)
    assert reply.startswith("[error]")
    assert bench.parse_letter(reply) is None


def test_missing_model_still_stops_the_run(monkeypatch):
    def gone(*_a, **_k):
        raise ollama.ResponseError("model not found", 404)

    monkeypatch.setattr(bench, "_chat", gone)
    with pytest.raises(ollama.ResponseError):
        bench._answer("m", "q", 8)
