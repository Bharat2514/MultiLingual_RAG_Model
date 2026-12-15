"""On-disk checkpoints so an interrupted eval run can pick up where it stopped.

A full run takes well over an hour (the rerank arms alone are ~40 minutes and
generation makes two LLM calls per question), so a laptop sleep or restart used
to throw all of it away. Every finished retrieval arm and every generated
answer is now written to disk as soon as it exists; `--resume` reads them back
and only does the remaining work.

Checkpoints are keyed by everything that changes the numbers (corpus
fingerprint, the questions asked, retrieval settings, models, LLM provider), so
a resume never mixes results from a different configuration into the report.
Code changes are *not* part of the key: after changing the pipeline, run
without `--resume`.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from . import EVAL_ROOT
from .generation_eval import AnswerScore
from .judge import Judgement
from .metrics import QueryScore

CHECKPOINT_ROOT = EVAL_ROOT / ".cache" / "checkpoints"


def config_key(parts: dict[str, Any]) -> str:
    blob = json.dumps(parts, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _from_dict(cls, data: dict[str, Any]):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in names})


class Checkpoint:
    """One directory per configuration key, holding arms and answers."""

    def __init__(self, kind: str, key: str, root: Path | None = None) -> None:
        self.directory = (root or CHECKPOINT_ROOT) / f"{kind}-{key}"

    # --- retrieval arms: one JSON file each, written when the arm completes ---

    def _arm_path(self, arm_id: str) -> Path:
        return self.directory / f"arm-{arm_id}.json"

    def load_arm(self, arm_id: str) -> list[QueryScore] | None:
        path = self._arm_path(arm_id)
        if not path.exists():
            return None
        rows = json.loads(path.read_text(encoding="utf-8"))
        return [_from_dict(QueryScore, row) for row in rows]

    def save_arm(self, arm_id: str, scores: list[QueryScore]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._arm_path(arm_id)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps([asdict(s) for s in scores], ensure_ascii=False),
            encoding="utf-8",
        )
        tmp.replace(path)  # atomic: a crash mid-write never leaves half a file

    # --- generation: one JSON line per answer, appended as it is produced ----

    @property
    def _answers_path(self) -> Path:
        return self.directory / "answers.jsonl"

    def load_answers(self) -> dict[str, AnswerScore]:
        """Completed answers by question id.

        Answers that failed with a provider error are left out so a resume
        retries them, and a truncated last line (crash mid-write) is skipped.
        """
        path = self._answers_path
        if not path.exists():
            return {}
        done: dict[str, AnswerScore] = {}
        kept: list[str] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("error"):
                continue
            kept.append(line)
            judgement = row.get("judgement")
            score = _from_dict(AnswerScore, {**row, "judgement": None})
            if judgement:
                score.judgement = _from_dict(Judgement, judgement)
            done[score.question_id] = score
        # Rewrite with only the good lines, so new answers are not appended onto
        # a half-written one and lost with it on the next resume.
        path.write_text("".join(f"{line}\n" for line in kept), encoding="utf-8")
        return done

    def reset_answers(self) -> None:
        self._answers_path.unlink(missing_ok=True)

    def append_answer(self, score: AnswerScore) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        with self._answers_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(score), ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
