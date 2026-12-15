
# LLM_app/main.py

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from .config import STATIC_DIR
from .mcp_server import install_mcp, mcp_lifespan
from .observability import init_tracing, shutdown_tracing
from .routers import all_routers


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Lifespan приложения: Phoenix (если включён) + session manager MCP.

    `init_tracing` идемпотентен и при `PHOENIX_ENABLED=0` ничего не делает,
    поэтому локальный запуск без Phoenix остаётся прежним.
    """
    init_tracing()
    # Смонтированное приложение свой lifespan не запускает, поэтому session
    # manager MCP поднимает хост (см. mcp_server/server.py).
    try:
        async with mcp_lifespan(app):
            yield
    finally:
        shutdown_tracing()


# telemetry={"tracing": False} — отключает ВСТРОЕННУЮ телеметрию FastAPI 0.143.
# Она сама включает спаны `WS /ws_lg`, `GET /ui_lg`, `fastapi.endpoint`,
# `fastapi.dependencies`, как только видит глобальный tracer provider от
# Phoenix. Наши спаны (`turn`, `node.*`, LLM) создаёт observability.span(),
# поэтому встроенная телеметрия только засоряет трейс HTTP-шумом.
app = FastAPI(lifespan=lifespan, telemetry={"tracing": False})
# Путь к статике берётся из config.py (PROJECT_ROOT / "static"), а не
# пересчитывается здесь через dirname(dirname(abspath(__file__))): один
# источник правды для путей проекта.
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
else:
    print(f">>> WARN: каталог статики не найден: {STATIC_DIR}")


for r in all_routers:
    app.include_router(r)

# MCP Streamable HTTP по пути /mcp (по умолчанию). Монтируется после
# роутеров, чтобы конкретные пути приложения проверялись первыми.
install_mcp(app)

