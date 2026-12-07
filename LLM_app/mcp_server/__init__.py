# LLM_app/mcp_server/__init__.py

"""
MCP-сервер проекта: те же блоки пайплайна, но по протоколу MCP.

Сервер не запускается отдельным процессом: он смонтирован в FastAPI
(`LLM_app/main.py`) по пути `/mcp` и живёт в том же процессе, что и чат.
Поэтому модель эмбеддингов загружается один раз на инстанс.
"""

from .server import MCP_PATH, install_mcp, mcp, mcp_lifespan

__all__ = ["MCP_PATH", "install_mcp", "mcp", "mcp_lifespan"]
