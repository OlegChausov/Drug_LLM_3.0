# eval/evaluators.py

"""
Детерминированные метрики: без LLM, без сети, без стоимости.

Это основной слой eval: градер, маршрут, поисковый запрос, формат и цитаты
считаются кодом. LLM-судья (judge.py) добавляет только смысловые метрики —
faithfulness / relevance / completeness.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .dataset import EvalCase
from .pipeline import CaseResult, TurnTrace, branch_of

_URL_IN_ANSWER_RE = re.compile(r"https?://[^\s)\]>,]+", re.IGNORECASE)
_URL_IN_CONTEXT_RE = re.compile(r"^URL:\s*(\S+)", re.MULTILINE | re.IGNORECASE)


@dataclass(slots=True)
class Score:
    name: str
    value: float
    passed: bool | None = None
    comment: str = ""


@dataclass(slots=True)
class Aggregate:
    name: str
    n: int
    mean: float
    pass_rate: float | None = None


def _alternatives(value: str | None) -> set[str]:
    if not value:
        return set()
    return {part.strip() for part in str(value).split("|") if part.strip()}


def _norm_url(url: str) -> str:
    return url.rstrip(".,;:!?)]}\"'")


# Проверка цитат для веб-ветки: работает, только когда поиск реально вернул URL.
def _citation_score(trace: TurnTrace) -> Score:
    context_urls = {_norm_url(url) for url in _URL_IN_CONTEXT_RE.findall(trace.web_context or "")}
    answer_urls = {_norm_url(url) for url in _URL_IN_ANSWER_RE.findall(trace.answer or "")}
    cited = bool(context_urls & answer_urls)
    if not context_urls:
        return Score(
            "web.citation",
            0.0,
            False,
            "в web_context нет URL — нечего цитировать",
        )
    return Score(
        "web.citation",
        1.0 if cited else 0.0,
        cited,
        f"cited={sorted(answer_urls)[:3]} context={sorted(context_urls)[:3]}",
    )


def score_case(case: EvalCase, result: CaseResult) -> list[Score]:
    """Посчитать все код-метрики кейса."""
    scores: list[Score] = []

    if result.error:
        scores.append(Score("case.error", 0.0, False, result.error))

    for index, trace in enumerate(result.turns, 1):
        actual_branch = branch_of(trace)

        expected_branch = case.expected_branches[index - 1] if index - 1 < len(case.expected_branches) else None
        if expected_branch:
            allowed = _alternatives(expected_branch)
            ok = actual_branch in allowed
            scores.append(
                Score(
                    f"branch.t{index}",
                    1.0 if ok else 0.0,
                    ok,
                    f"expected={sorted(allowed)} actual={actual_branch}",
                )
            )

        expected_verdict = case.expected_verdicts[index - 1] if index - 1 < len(case.expected_verdicts) else None
        if expected_verdict:
            allowed = _alternatives(expected_verdict)
            ok = trace.verdict in allowed
            scores.append(
                Score(
                    f"verdict.t{index}",
                    1.0 if ok else 0.0,
                    ok,
                    f"expected={sorted(allowed)} actual={trace.verdict or '—'}",
                )
            )

        # answered/unverified обязаны иметь непустой текст (кроме failed).
        if actual_branch in ("ok", "web", "unverified"):
            has_text = bool((trace.answer or "").strip())
            scores.append(
                Score(
                    f"answer.nonempty.t{index}",
                    1.0 if has_text else 0.0,
                    has_text,
                    f"answer_chars={len(trace.answer or '')}",
                )
            )

        if actual_branch == "web" and (trace.web_context or "").strip():
            # Цитаты проверяем только когда веб реально дал источники:
            # упавший поиск уже наказан метрикой branch.
            scores.append(_citation_score(trace))

        if trace.error:
            scores.append(Score(f"turn.error.t{index}", 0.0, False, trace.error))

    # Поисковый запрос проверяем у последнего хода: именно он идёт в #7.
    if case.expected_missing_terms and result.turns:
        last = result.turns[-1]
        query = (last.search_query or "").lower()
        hits = [term for term in case.expected_missing_terms if term.lower() in query]
        value = len(hits) / len(case.expected_missing_terms)
        scores.append(
            Score(
                "missing.terms",
                value,
                value >= 1.0,
                f"query={last.search_query!r} hits={hits}",
            )
        )

    return scores


def _family(name: str) -> str:
    return re.sub(r"\.t\d+$", "", name)


def aggregate(scores: list[Score]) -> list[Aggregate]:
    """Средние и pass-rate по семействам метрик."""
    grouped: dict[str, list[Score]] = {}
    for score in scores:
        grouped.setdefault(_family(score.name), []).append(score)

    result: list[Aggregate] = []
    for name, items in sorted(grouped.items()):
        values = [item.value for item in items]
        passed = [item.passed for item in items if item.passed is not None]
        result.append(
            Aggregate(
                name=name,
                n=len(items),
                mean=sum(values) / len(values) if values else 0.0,
                pass_rate=(sum(1 for item in passed if item) / len(passed)) if passed else None,
            )
        )
    return result


__all__ = ["Aggregate", "Score", "aggregate", "score_case"]
