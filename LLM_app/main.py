
# LLM_app/main.py

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from .config import STATIC_DIR
from .mcp_server import install_mcp, mcp_lifespan
from .routers import all_routers


# lifespan поднимает session manager MCP: смонтированное приложение свой
# lifespan не запускает, поэтому это делает хост (см. mcp_server/server.py).
app = FastAPI(lifespan=mcp_lifespan)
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

