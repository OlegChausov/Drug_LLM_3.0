# eval/pipeline.py

"""
Прогон одного кейса через настоящий граф приложения.

Почему не `run_turn`:
    `run_turn` возвращает только `TurnResult` (outcome, answer, reply), а
    eval нужны ещё `verdict`, `search_query`, `chunks`, `web_context` и
    маршрут. Поэтому кейс идёт через `TURN_GRAPH.ainvoke` — тот же граф, что
    и в проде, — а commit в #3 делается здесь, как в `turn.py`.

Каждый кейс получает свой `Context`: журнал не протекает между кейсами.
Многоходовый кейс прогоняется в одном `Context`, чтобы проверить follow-up
и перенос сущностей.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from LLM_app.observability import collect_tokens, span

from .dataset import EvalCase


@dataclass(slots=True)
class TurnTrace:
    question: str
    outcome: str = "failed"
    verdict: str = ""
    reason: str = ""
    search_query: str = ""
    answer: str = ""
    chunks: list[dict[str, Any]] = field(default_factory=list)
    web_context: str = ""
    web_attempted: bool = False
    # Токены и число вызовов — для сводки отчёта.
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    latency_s: float = 0.0
    error: str = ""


@dataclass(slots=True)
class CaseResult:
    case_id: str
    turns: list[TurnTrace] = field(default_factory=list)
    latency_s: float = 0.0
    error: str = ""


def _close_open_turn(ctx: Any) -> None:
    """Закрыть открытый ход, если граф упал после `stash`."""
    if not ctx.is_open:
        return
    try:
        from LLM_app.langgraph.message import AssistantMessage

        ctx.commit(len(ctx) - 1, AssistantMessage(text=None, source="error"))
    except Exception as exc:  # noqa: BLE001 — закрытие не должно скрывать ошибку
        print(f">>> EVAL ROLLBACK: {type(exc).__name__}: {exc}")


def _trace_from_state(question: str, state: dict[str, Any], latency_s: float) -> TurnTrace:
    verdict = state.get("verdict")
    answer = state.get("answer")

    chunks = []
    for chunk in state.get("chunks") or []:
        chunks.append(
            {
                "id": getattr(chunk, "id", ""),
                "document": getattr(chunk, "document", ""),
                "section": getattr(chunk, "section", ""),
                "score": getattr(chunk, "score", 0.0),
                "text": getattr(chunk, "text", ""),
            }
        )

    return TurnTrace(
        question=question,
        outcome=str(state.get("outcome") or "failed"),
        verdict=str(getattr(verdict, "verdict", "") or ""),
        reason=str(getattr(verdict, "reason", "") or ""),
        search_query=str(getattr(verdict, "search_query", "") or ""),
        answer=str(getattr(answer, "text", "") or ""),
        chunks=chunks,
        web_context=str(state.get("web_context") or ""),
        web_attempted=bool(getattr(verdict, "needs_web", False)),
        latency_s=latency_s,
    )


# Собирает токены/вызовы для сводки отчёта; на метрики не влияет.
def _apply_usage(trace: TurnTrace, usage: Any) -> None:
    if usage is None:
        return
    trace.input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
    trace.output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
    trace.total_tokens = int(getattr(usage, "total_tokens", 0) or 0)
    trace.llm_calls = int(getattr(usage, "calls", 0) or 0)


async def run_case(case: EvalCase) -> CaseResult:
    """Прогнать все ходы кейса. Исключения не пробрасываются наружу."""
    from LLM_app.langgraph.context import Context
    from LLM_app.langgraph.graph import TURN_GRAPH

    started = time.perf_counter()
    ctx = Context()
    traces: list[TurnTrace] = []

    with span("eval.case", **{"eval.case_id": case.id, "eval.turns": len(case.turns)}) as current:
        for index, question in enumerate(case.turns, 1):
            turn_started = time.perf_counter()
            try:
                with collect_tokens() as usage:
                    state = await TURN_GRAPH.ainvoke({"question": question, "session": ctx})
            except Exception as exc:  # noqa: BLE001 — один кейс не валит прогон
                _close_open_turn(ctx)
                trace = TurnTrace(
                    question=question,
                    latency_s=time.perf_counter() - turn_started,
                    error=f"{type(exc).__name__}: {exc}",
                )
                _apply_usage(trace, usage)
                traces.append(trace)
                current.set_attribute("eval.error", trace.error)
                break

            latency = time.perf_counter() - turn_started
            try:
                turn = state.get("turn")
                if turn is not None and ctx.is_open:
                    ctx.commit(turn, state.get("answer"))
            except Exception as exc:  # noqa: BLE001
                _close_open_turn(ctx)
                trace = _trace_from_state(question, state, latency)
                _apply_usage(trace, usage)
                trace.error = f"commit: {type(exc).__name__}: {exc}"
                traces.append(trace)
                current.set_attribute("eval.error", trace.error)
                break

            trace = _trace_from_state(question, state, latency)
            _apply_usage(trace, usage)
            traces.append(trace)
            current.set_attribute(f"eval.turn{index}.branch", _branch_of(trace))
            current.set_attribute(f"eval.turn{index}.verdict", trace.verdict)
            if trace.search_query:
                current.set_attribute(f"eval.turn{index}.search_query", trace.search_query)

    result = CaseResult(
        case_id=case.id,
        turns=traces,
        latency_s=time.perf_counter() - started,
        error=next((trace.error for trace in traces if trace.error), ""),
    )
    return result


def _branch_of(trace: TurnTrace) -> str:
    """Фактическая ветка кейса по следу хода."""
    if trace.error:
        return "error"
    if trace.outcome == "unverified":
        return "unverified"
    if trace.web_attempted:
        return "web"
    if trace.outcome == "failed":
        return "failed"
    return "ok"


def branch_of(trace: TurnTrace) -> str:
    return _branch_of(trace)


__all__ = ["CaseResult", "TurnTrace", "branch_of", "run_case"]
