# LLM_app/mcp_server/tools.py

"""
Две MCP-тулзы. Логики здесь нет: это тонкие адаптеры над существующими
блоками пайплайна.

    rag_search     #1 extract_query + #2 retrieve  → тот же контекст, что у LLM
    ask_assistant  #0 … #10 через run_turn          → готовый ответ клиенту

Обе тулзы возвращают чистый текст: клиенту не нужно разбирать JSON и
метаданные. `structured_output=False` отключает outputSchema/structuredContent,
которые SDK иначе добавляет автоматически.
"""

from __future__ import annotations

from mcp.server import MCPServer
from mcp.types import ToolAnnotations

from LLM_app.langgraph.context import Context
from LLM_app.langgraph.generate import GENERATE_CONTEXT_MAX_CHARS
from LLM_app.langgraph.message import chunks_block
from LLM_app.langgraph.rag import extract_query, retrieve
from LLM_app.langgraph.turn import run_turn

CONTEXT_HEADER = "=== КОНТЕКСТ ===\n"
EMPTY_ANSWER = "В базе инструкций нет информации по этому вопросу."
FAILED_ANSWER = "Не удалось получить ответ."

RAG_SEARCH_DESCRIPTION = """\
Поиск по локальной базе инструкций лекарственных препаратов.

Возвращает готовый текст: пронумерованные фрагменты инструкций с названием
документа и раздела. Поиск гибридный: Qdrant по смыслу вопроса + обход графа
Neo4j.

Используй, когда нужны первоисточники, цитаты или сам найденный контекст.
Для готового ответа пользователю используй ask_assistant.

Если по вопросу ничего не найдено, возвращает одну фразу об этом.
"""

ASK_ASSISTANT_DESCRIPTION = """\
Готовый ответ ассистента на вопрос о лекарстве.

Проводит вопрос по полному пайплайну приложения: разбор сущностей, гибридный
поиск, генерация, проверка градером и при необходимости веб-поиск. Возвращает
готовый текст ответа.

Используй по умолчанию для любых вопросов про препараты. Ответ может быть
основан на базе инструкций, на веб-поиске или быть отказом, если
подтверждённых данных нет.

Возвращает только текст ответа, без JSON и метаданных.
"""


def _clean_question(question: str) -> str:
    text = (question or "").strip()
    if not text:
        raise ValueError("question не может быть пустым")
    return text


def register(mcp: MCPServer) -> None:
    """Зарегистрировать тулзы на сервере."""

    @mcp.tool(
        name="rag_search",
        title="Поиск по инструкциям",
        description=RAG_SEARCH_DESCRIPTION,
        annotations=ToolAnnotations(
            readOnlyHint=True,
            openWorldHint=False,
        ),
        structured_output=False,
    )
    async def rag_search(question: str) -> str:
        """Найти контекст по вопросу (тот же, что уходит в LLM)."""
        text = _clean_question(question)

        # #1 — разбор вопроса. Ошибка модели не бросается: пустой результат
        # означает «сущностей нет», как и в обычном пайплайне.
        query = await extract_query(text)
        entities = query.get("entities") or []
        relation_types = query.get("relation_types") or []

        # #2 выполняется только при непустых entities — ровно как в graph.py
        # (route_after_ner). Векторный поиск при пустых сущностях не делаем:
        # это и есть «такой же поиск, как в human-режиме».
        if not entities:
            return EMPTY_ANSWER

        chunks = await retrieve(text, entities, relation_types)
        if not chunks:
            return EMPTY_ANSWER

        context_block, _ = chunks_block(chunks, GENERATE_CONTEXT_MAX_CHARS)
        return context_block.removeprefix(CONTEXT_HEADER)

    @mcp.tool(
        name="ask_assistant",
        title="Ответ ассистента",
        description=ASK_ASSISTANT_DESCRIPTION,
        annotations=ToolAnnotations(
            readOnlyHint=True,
            openWorldHint=True,
        ),
        structured_output=False,
    )
    async def ask_assistant(question: str) -> str:
        """Провести вопрос по полному пайплайну и вернуть ответ."""
        text = _clean_question(question)

        # Свежий журнал на вызов: каждый вызов независим. Для диалога с
        # историей клиент передаёт контекст сам (или это отдельная задача).
        result = await run_turn(Context(), text)

        return result.reply or FAILED_ANSWER
