# LLM_app/mcp_server/server.py

"""
Сборка MCP-сервера и его подключение к FastAPI.

Транспорт — Streamable HTTP. Эндпоинт монтируется в существующее приложение:

    LLM_app.main:app
      ├── /ui_lg, /widget, /ws_lg
      └── /mcp/          ← этот сервер

Почему не отдельный процесс: RAG-функции используют модель эмбеддингов
(~2 ГБ). Отдельный процесс загрузил бы вторую копию, а при монтировании
она одна на инстанс.

Важно: lifespan смонтированного Starlette-приложения FastAPI не запускает.
Поэтому `mcp.session_manager.run()` входит в lifespan самого FastAPI —
без этого первый же запрос к /mcp падает с
`RuntimeError: Task group is not initialized`.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

MCP_PATH = os.getenv("MCP_PATH", "/mcp").rstrip("/") or "/mcp"
MCP_API_KEY = os.getenv("MCP_API_KEY", "").strip()


def _env_list(name: str) -> list[str]:
    """Список значений из env через запятую (пустые элементы отбрасываются)."""
    return [item.strip() for item in os.getenv(name, "").split(",") if item.strip()]


# MCP SDK по умолчанию разрешает только Host вида 127.0.0.1:<port>. За nginx
# (и на внешнем домене) браузер/клиент шлёт Host без порта или свой домен,
# и SDK отвечает 421 Invalid Host header. Поэтому базовый список включает
# localhost без порта, а внешние хосты задаются в MCP_ALLOWED_HOSTS
# (например MCP_ALLOWED_HOSTS=demo.example.com,www.demo.example.com).
_MCP_ALLOWED_HOSTS = _env_list("MCP_ALLOWED_HOSTS") or [
    "127.0.0.1",
    "127.0.0.1:*",
    "localhost",
    "localhost:*",
    "[::1]",
    "[::1]:*",
]
_MCP_ALLOWED_ORIGINS = _env_list("MCP_ALLOWED_ORIGINS") or [
    "http://127.0.0.1",
    "http://127.0.0.1:*",
    "http://localhost",
    "http://localhost:*",
    "http://[::1]",
    "http://[::1]:*",
]
_MCP_TRANSPORT_SECURITY = TransportSecuritySettings(
    enable_dns_rebinding_protection=True,
    allowed_hosts=_MCP_ALLOWED_HOSTS,
    allowed_origins=_MCP_ALLOWED_ORIGINS,
)

mcp = MCPServer(
    "drug-llm",
    title="Drug LLM",
    description=(
        "Поиск по базе инструкций лекарственных препаратов и полный ответ "
        "ассистента (RAG + граф знаний + веб-поиск)."
    ),
    instructions=(
        "На вопросы о лекарствах (эффекты, взаимодействия, дозировки, "
        "противопоказания, показания) по умолчанию вызывай ask_assistant и "
        "верни его текст пользователю как есть. rag_search вызывай только "
        "когда пользователь просит источники, цитаты или сам найденный "
        "контекст. Обе тулзы возвращают готовый текст: не оборачивай его в "
        "JSON и не добавляй поля mode/entities/sources/outcome. Если тулза "
        "сообщила, что информации нет, так и скажи одной фразой."
    ),
    version="3.0",
)

# Приложение MCP создаётся на импорте: только после этого появляется
# `mcp.session_manager`, который нужен lifespan'у. Внутренний путь равен
# MCP_PATH, а монтируется оно в корень — иначе Starlette отвечает на /mcp
# редиректом 307 на /mcp/, а не все MCP-клиенты его повторяют.
#
# stateless_http=True: тулзы не хранят состояние между вызовами, а клиенты
# (Zoo Code) переиспользуют Mcp-Session-Id после рестарта сервера или
# 30-минутного idle timeout и получают "Session not found". В stateless-режиме
# каждый POST обслуживается без серверной сессии.
MCP_APP = mcp.streamable_http_app(
    streamable_http_path=MCP_PATH,
    stateless_http=True,
    transport_security=_MCP_TRANSPORT_SECURITY,
)


@asynccontextmanager
async def mcp_lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Lifespan FastAPI: поднять и корректно закрыть сессии MCP."""
    async with mcp.session_manager.run():
        yield


def _path_is_mcp(path: str) -> bool:
    return path == MCP_PATH or path.startswith(MCP_PATH + "/")


def install_mcp(app: FastAPI) -> None:
    """Смонтировать MCP в приложение и включить проверку API-ключа.

    `MCP_API_KEY` пустой — авторизация выключена (локальная разработка).
    Если задан, клиент обязан прислать заголовок `X-API-Key`. ZooCode умеет
    передавать произвольные заголовки, так что это работает без OAuth.
    """
    if MCP_API_KEY:

        @app.middleware("http")
        async def _mcp_auth(request: Request, call_next) -> Response:
            if _path_is_mcp(request.url.path):
                if request.headers.get("x-api-key") != MCP_API_KEY:
                    return JSONResponse(
                        {"error": "unauthorized"},
                        status_code=401,
                    )
            return await call_next(request)

    # Mount("/") + streamable_http_path=MCP_PATH → публичный ровно MCP_PATH,
    # без редиректа /mcp → /mcp/. Монтируется последним: конкретные маршруты
    # приложения уже зарегистрированы и проверяются раньше.
    app.mount("/", MCP_APP)


# Регистрация тулз — в конце: `register` использует уже созданный `mcp`.
# Импорт внизу, чтобы не было цикла server → tools → server.
from .tools import register  # noqa: E402

register(mcp)
