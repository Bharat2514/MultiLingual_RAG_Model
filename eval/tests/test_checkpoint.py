"""Checkpoints: round-trip, crash-truncated lines, and retrying failed answers."""

from __future__ import annotations

from harness.checkpoint import Checkpoint, config_key
from harness.generation_eval import AnswerScore
from harness.judge import Judgement
from harness.metrics import QueryScore


def _answer(qid: str, error: str | None = None) -> AnswerScore:
    return AnswerScore(
        question_id=qid,
        kind="factoid",
        lang="hi",
        answerable=True,
        abstained=False,
        language_ok=True,
        grounded=True,
        citation_correct=True,
        latency_ms=12.5,
        input_tokens=100,
        output_tokens=20,
        cost_usd=0.0001,
        answer="उत्तर",
        error=error,
        judgement=None if error else Judgement(0.9, 0.8, 1.0, 0.7, reason="ok"),
    )


def test_key_changes_with_configuration():
    assert config_key({"model": "a"}) == config_key({"model": "a"})
    assert config_key({"model": "a"}) != config_key({"model": "b"})


def test_arm_round_trip(tmp_path):
    ckpt = Checkpoint("retrieval", "k", root=tmp_path)
    assert ckpt.load_arm("dense") is None
    score = QueryScore("q1", "factoid", "en", *[1.0] * 10, 3.2, ["c1"], ["c1"])
    ckpt.save_arm("dense", [score])
    assert ckpt.load_arm("dense") == [score]


def test_answers_round_trip_and_survive_a_truncated_line(tmp_path):
    ckpt = Checkpoint("generation", "k", root=tmp_path)
    ckpt.append_answer(_answer("q1"))
    ckpt.append_answer(_answer("q2", error="LLMUnavailableError: 429"))
    with ckpt._answers_path.open("a", encoding="utf-8") as fh:
        fh.write('{"question_id": "q3", "ki')  # killed mid-write

    done = ckpt.load_answers()
    assert list(done) == ["q1"]  # the error is retried, the torn line dropped
    assert done["q1"].judgement == _answer("q1").judgement

    ckpt.append_answer(_answer("q4"))
    assert set(ckpt.load_answers()) == {"q1", "q4"}


def test_reset_discards_answers(tmp_path):
    ckpt = Checkpoint("generation", "k", root=tmp_path)
    ckpt.append_answer(_answer("q1"))
    ckpt.reset_answers()
    assert ckpt.load_answers() == {}
