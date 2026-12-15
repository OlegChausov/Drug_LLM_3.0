# LLM_app/langgraph/turn.py

"""
Один ход целиком: вызов графа, запись терминального ответа, выбор текста.

    run_turn(session, question)
        │
        ├─ request_slot: TURN_GRAPH.ainvoke(...)     ← graph.py
        ├─ #3 commit(turn, answer)                  ← context.py
        └─ outcome → reply                          ← #6 / #8 / #10

Почему `commit` и стрим снаружи графа:
    граф не должен записывать терминальный ответ до того, как ход завершён.
    Если `ainvoke` упадёт после `stash`, в журнале остался бы открытый ход,
    и следующий вопрос оказался бы вторым вопросом подряд. Поэтому `run_turn`
    закрывает такой ход `AssistantMessage(text=None, source="error")`.

`answer` и `reply` — разные поля:
    `answer` — то, что попадёт в журнал #3 (при `unverified` это черновик с
    `hallucinated=True`, при `failed` — сообщение без текста);
    `reply` — то, что уйдёт клиенту (#10 — текст ответа, #6/#8 — фиксированные
    фразы). Совпадают они только на `answered`.

`request_slot` оборачивает ТОЛЬКО вычисления. Отправка кадров в WebSocket —
уже без слота: медленный клиент не должен держать очередь остальных запросов.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from LLM_app.llm import request_slot
from LLM_app.observability import span

from .context import Context
from .graph import TURN_GRAPH, Outcome, TurnState
from .message import AssistantMessage
from .stream import REPLY_HALLUCINATION, REPLY_NO_ANSWER


@dataclass(slots=True, frozen=True)
class TurnResult:
    """Итог хода для worker'а.

    `answer` нужен для логов и отладки; клиенту уходит только `reply`.
    """

    outcome: Outcome
    answer: AssistantMessage | None
    reply: str
    # True, если финальный потоковый ответ (#9) уже отправлен клиенту
    # по мере генерации — worker'у не нужно повторно слать reply.
    streamed: bool = False


def _close_open_turn(session: Context) -> None:
    """Закрыть ход, если `stash` успел его открыть, а ход не завершился.

    Без этого следующий вопрос лёг бы вторым вопросом подряд и сломал
    чередование ролей в журнале #3.
    """
    if not session.is_open:
        return
    try:
        session.commit(
            len(session) - 1,
            AssistantMessage(text=None, source="error"),
        )
        print(">>> #3 ROLLBACK: открытый ход закрыт как ошибка")
    except Exception as exc:  # noqa: BLE001 — закрытие не должно прятать отмену
        print(f">>> #3 ROLLBACK ERROR: {type(exc).__name__}: {exc}")


def reply_for(result: TurnState) -> str:
    """Что отправить клиенту: текст #10 либо фиксированный #6 / #8.

    `answered` без текста (модель вернула пустую строку) — это «ответа нет»,
    а не пустой кадр: клиент не должен остаться без реакции.
    """
    if result.get("outcome") == "answered":
        answer = result.get("answer")
        if answer is not None and answer.text:
            return answer.text
        return REPLY_NO_ANSWER
    if result.get("outcome") == "unverified":
        return REPLY_HALLUCINATION
    return REPLY_NO_ANSWER


async def run_turn(
    session: Context,
    question: str,
    on_chunk: Callable[[str], Awaitable[None]] | None = None,
) -> TurnResult:
    """Провести один вопрос по графу и закрыть ход в журнале #3.

    Корневой спан `turn` — граница запроса для Phoenix: к нему цепляются
    спаны узлов #1–#9, а outcome и длина ответа пишутся сюда.

    `on_chunk` передаётся в граф для потоковой финальной генерации #9
    (WebSocket-сессия). Без него (eval) граф работает как раньше.
    """
    with span(
        "turn",
        **{
            "turn.question": question,
            "session.messages": len(session),
        },
    ) as current:
        result = await _run_turn(session, question, on_chunk)
        current.set_attribute("turn.outcome", result.outcome)
        current.set_attribute("turn.reply_chars", len(result.reply))
        current.set_attribute("turn.streamed", result.streamed)
        current.set_attribute("session.messages_after", len(session))
        return result


async def _run_turn(
    session: Context,
    question: str,
    on_chunk: Callable[[str], Awaitable[None]] | None = None,
) -> TurnResult:
    label = question[:8] or "req"
    try:
        async with request_slot(label):
            payload: TurnState = {"question": question, "session": session}
            if on_chunk is not None:
                payload["on_chunk"] = on_chunk
            result: TurnState = await TURN_GRAPH.ainvoke(payload)
    except asyncio.CancelledError:
        # Отмена — штатное завершение WebSocket-сессии: ход всё равно
        # нужно закрыть, иначе журнал останется в «вопросе без ответа».
        _close_open_turn(session)
        raise
    except Exception as exc:
        print(f">>> run_turn: {type(exc).__name__}: {exc}")
        _close_open_turn(session)
        return TurnResult("failed", None, REPLY_NO_ANSWER)

    turn = result.get("turn")
    answer = result.get("answer")

    try:
        if turn is not None and session.is_open:
            session.commit(turn, answer)
    except Exception as exc:
        # Сюда попадаем, только если граф вернул несогласованный результат
        # (например, `answer` нет при открытом ходе). Журнал важнее ответа:
        # закрываем ход как ошибку и сообщаем клиенту #8.
        print(f">>> #3 COMMIT ERROR: {type(exc).__name__}: {exc}")
        _close_open_turn(session)
        return TurnResult("failed", None, REPLY_NO_ANSWER)

    return TurnResult(
        outcome=result.get("outcome", "failed"),
        answer=answer,
        reply=reply_for(result),
        streamed=bool(result.get("streamed", False)),
    )


__all__ = ["TurnResult", "reply_for", "run_turn"]
