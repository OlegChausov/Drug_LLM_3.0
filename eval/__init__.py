# eval/__init__.py

"""
Офлайн-eval пайплайна Drug LLM.

Пакет не входит в прод-путь: его запускает отдельный контейнер

    docker compose --profile eval run --rm eval python -m eval

или локально

    python -m eval

Слои:
    dataset.py    — чтение golden.jsonl;
    pipeline.py   — прогон кейса через TURN_GRAPH;
    evaluators.py — детерминированные метрики (код, без LLM);
    judge.py      — LLM-судья через OpenAI-совместимый API;
    report.py     — сводка и markdown-отчёт;
    run.py        — CLI и стадии прогона.
"""

__all__ = []
