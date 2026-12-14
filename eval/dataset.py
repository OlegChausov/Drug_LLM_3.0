# eval/dataset.py

"""
Чтение golden-набора.

Формат — JSONL: один кейс на строку. Минимально:

    {"id": "sertraline-side-effects",
     "question": "Какие нежелательные реакции у сертралина?",
     "expected_branch": "ok",
     "expected_verdict": "ok"}

Многоходовый кейс:

    {"id": "followup-pregnancy",
     "turns": ["Какие нежелательные реакции у сертралина?",
               "А можно ли его принимать при беременности?"],
     "expected_branches": ["ok", "ok"],
     "expected_verdicts": ["ok", "ok"]}

`expected_branch` — скаляр или список по ходам. Допустимые значения:
    ok | web | unverified | failed | error
Можно писать альтернативы через `|`: "web|failed".

`expected_verdict` — ok | incomplete | hallucination (или альтернативы).
`expected_missing_terms` — слова, которые должны попасть в поисковый запрос
#5 для веб-ветки. Проверяются только у последнего хода.

`tags` и `notes` — необязательные пометки для навигации по набору.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VALID_BRANCHES = {"ok", "web", "unverified", "failed", "error"}
VALID_VERDICTS = {"ok", "incomplete", "hallucination"}


@dataclass(slots=True)
class EvalCase:
    id: str
    turns: list[str]
    expected_branches: list[str | None] = field(default_factory=list)
    expected_verdicts: list[str | None] = field(default_factory=list)
    expected_missing_terms: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    notes: str = ""

    @property
    def question(self) -> str:
        return self.turns[0] if self.turns else ""


def _as_per_turn(value: Any, count: int) -> list[Any]:
    """Скаляр относим к последнему ходу, список — по ходам."""
    if value is None:
        return [None] * count
    if isinstance(value, str):
        result: list[Any] = [None] * count
        if count:
            result[-1] = value
        return result
    if isinstance(value, (list, tuple)):
        result = [None] * count
        for index, item in enumerate(value[:count]):
            result[index] = item
        return result
    return [None] * count


def _validate_alternatives(value: str | None, valid: set[str], where: str) -> None:
    if not value:
        return
    for part in str(value).split("|"):
        part = part.strip()
        if part and part not in valid:
            raise ValueError(f"{where}: неизвестное значение {part!r}, допустимо {sorted(valid)}")


def _parse_case(data: dict[str, Any], where: str) -> EvalCase:
    case_id = str(data.get("id") or "").strip()
    if not case_id:
        raise ValueError(f"{where}: поле id обязательно")

    raw_turns = data.get("turns")
    if raw_turns is None:
        question = str(data.get("question") or "").strip()
        if not question:
            raise ValueError(f"{where}: нужен question или turns")
        turns = [question]
    else:
        if not isinstance(raw_turns, list) or not raw_turns:
            raise ValueError(f"{where}: turns должен быть непустым списком")
        turns = [str(item).strip() for item in raw_turns]
        if any(not item for item in turns):
            raise ValueError(f"{where}: пустой ход в turns")

    count = len(turns)
    branches = _as_per_turn(
        data.get("expected_branches", data.get("expected_branch")), count
    )
    verdicts = _as_per_turn(
        data.get("expected_verdicts", data.get("expected_verdict")), count
    )

    for index, branch in enumerate(branches):
        _validate_alternatives(branch, VALID_BRANCHES, f"{where}: expected_branches[{index}]")
    for index, verdict in enumerate(verdicts):
        _validate_alternatives(verdict, VALID_VERDICTS, f"{where}: expected_verdicts[{index}]")

    missing = data.get("expected_missing_terms") or []
    if isinstance(missing, str):
        missing = [missing]
    if not isinstance(missing, list):
        raise ValueError(f"{where}: expected_missing_terms должен быть списком")

    return EvalCase(
        id=case_id,
        turns=turns,
        expected_branches=branches,
        expected_verdicts=verdicts,
        expected_missing_terms=[str(item).strip() for item in missing if str(item).strip()],
        tags=[str(item).strip() for item in (data.get("tags") or []) if str(item).strip()],
        notes=str(data.get("notes") or ""),
    )


def load_dataset(path: str | Path) -> list[EvalCase]:
    """Прочитать JSONL. Пустые строки и `#`-комментарии пропускаются."""
    file = Path(path)
    if not file.is_file():
        raise FileNotFoundError(f"golden-набор не найден: {file}")

    cases: list[EvalCase] = []
    seen: set[str] = set()
    for lineno, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{file}:{lineno}: невалидный JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"{file}:{lineno}: ожидался JSON-объект")
        case = _parse_case(data, f"{file}:{lineno}")
        if case.id in seen:
            raise ValueError(f"{file}:{lineno}: повтор id {case.id!r}")
        seen.add(case.id)
        cases.append(case)

    if not cases:
        raise ValueError(f"{file}: пустой golden-набор")
    return cases


__all__ = ["EvalCase", "load_dataset", "VALID_BRANCHES", "VALID_VERDICTS"]
