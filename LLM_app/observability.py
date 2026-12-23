# LLM_app/observability.py

"""
Phoenix / OpenTelemetry tracing и учёт токенов для пайплайна.

Роль модуля:
    * это «провод» от проекта к Phoenix: Phoenix — только приёмник и UI
      трейсов, сам он ничего не видит и не оценивает. Пока не вызван
      init_tracing() и узлы/LLM не создают спаны, контейнер Phoenix остаётся
      пустым. Качество ответов считает eval/judge.py, а eval отправляет сюда же
      свои спаны (проект drug-llm-eval) и использует collect_tokens();
    * без `PHOENIX_ENABLED=1` всё превращается в no-op, поэтому локальные
      тесты и запуск без Phoenix работают как раньше;
    * приложение не должно зависеть от Phoenix: ошибки импорта/экспорта
      проглатываются, телеметрия не ломает запросы;
    * узлы графа (#1–#9), вызовы LLM и токены инструментируются одинаково
      в приложении и в eval-контейнере.

Что включает `PHOENIX_ENABLED=1`:
    * `phoenix.otel.register(...)` — OTLP-экспорт в Phoenix;
    * `auto_instrument=True` — OpenInference сам оборачивает LangChain/
      LangGraph-вызовы (включая ChatOpenAI и токены);
    * ручные спаны `node.*` вокруг узлов графа — чтобы в UI были видны
      вердикт градера, поисковый запрос, число чанков и т.п.

Переменные окружения:
    PHOENIX_ENABLED=1
    PHOENIX_COLLECTOR_ENDPOINT=http://phoenix:6006
    PHOENIX_PROJECT_NAME=drug-llm
"""

from __future__ import annotations

import functools
import inspect
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Iterator

try:  # opentelemetry-api есть в requirements; try — страховка для тестов
    from opentelemetry import trace
    from opentelemetry.trace import Status, StatusCode
except Exception:  # pragma: no cover — окружение без OTel
    trace = None  # type: ignore[assignment]
    Status = None  # type: ignore[assignment]
    StatusCode = None  # type: ignore[assignment]

_TRACER = None
_PROVIDER = None
_ENABLED = False
_MAX_ATTR_CHARS = 4000


@dataclass
class TokenUsage:
    """Счётчик токенов на один ход/кейс (eval)."""

    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, input_tokens: int, output_tokens: int) -> None:
        if input_tokens <= 0 and output_tokens <= 0:
            return
        self.input_tokens += max(0, int(input_tokens))
        self.output_tokens += max(0, int(output_tokens))
        self.calls += 1

    def as_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "calls": self.calls,
        }


_TOKEN_COLLECTOR: ContextVar[TokenUsage | None] = ContextVar(
    "drug_llm_token_collector", default=None
)


@contextmanager
def collect_tokens() -> Iterator[TokenUsage]:
    """Собирать токены всех LLM-вызовов внутри блока (для eval-отчёта).

    У созданных LLM-моделей есть `UsageCallbackHandler`, поэтому
    достаточно обернуть вызов графа/модели в `with collect_tokens() as usage`.
    На метрики eval не влияет — только на сводку токенов и число вызовов.
    """
    usage = TokenUsage()
    token = _TOKEN_COLLECTOR.set(usage)
    try:
        yield usage
    finally:
        _TOKEN_COLLECTOR.reset(token)


try:  # langchain-core есть в рантайме; try — чтобы модуль жил без него
    from langchain_core.callbacks import BaseCallbackHandler
except Exception:  # pragma: no cover
    BaseCallbackHandler = object  # type: ignore[misc,assignment]


class UsageCallbackHandler(BaseCallbackHandler):  # type: ignore[misc]
    """LangChain-callback: складывает prompt/eval count в активный сборщик.

    Модели создаются с этим обработчиком в `LLM_app/llm.py`. В обычном
    приложении сборщик (`collect_tokens`) не активен, поэтому обработчик
    ничего не делает; токены для Phoenix пишет OpenInference.
    """

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:  # noqa: ARG002
        collector = _TOKEN_COLLECTOR.get()
        if collector is None:
            return

        input_tokens = 0
        output_tokens = 0
        for batch in getattr(response, "generations", None) or []:
            for generation in batch:
                # OpenAI-совместимые API: LangChain кладёт usage в message.
                meta = getattr(
                    getattr(generation, "message", None), "usage_metadata", None
                )
                if isinstance(meta, dict):
                    input_tokens += int(meta.get("input_tokens") or 0)
                    output_tokens += int(meta.get("output_tokens") or 0)

        if input_tokens <= 0 and output_tokens <= 0:
            llm_output = getattr(response, "llm_output", None) or {}
            usage = llm_output.get("token_usage") or llm_output.get("usage") or {}
            input_tokens = int(
                usage.get("prompt_tokens") or usage.get("input_tokens") or 0
            )
            output_tokens = int(
                usage.get("completion_tokens") or usage.get("output_tokens") or 0
            )

        collector.add(input_tokens, output_tokens)


def _env_bool(name: str, default: bool = False) -> bool:
    value = str(os.getenv(name, "1" if default else "0")).strip().lower()
    return value in ("1", "true", "yes", "on")


def _otlp_http_endpoint(value: str) -> str:
    """Привести адрес Phoenix к OTLP/HTTP: `http://host:6006/v1/traces`."""
    endpoint = value.strip().rstrip("/")
    if not endpoint.startswith(("http://", "https://")):
        endpoint = "http://" + endpoint
    if not endpoint.endswith("/v1/traces"):
        endpoint += "/v1/traces"
    return endpoint


def _clip(value: str, limit: int = _MAX_ATTR_CHARS) -> str:
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 1)] + "…"


def _clean(value: Any) -> Any:
    """Привести значение к типу, который принимает OTel-атрибут."""
    if isinstance(value, (bool, int, float)):
        return value
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        return _clip(", ".join(str(item) for item in value))
    if isinstance(value, dict):
        return _clip(", ".join(f"{k}={v}" for k, v in value.items()))
    return _clip(str(value))


def _set(span: Any, key: str, value: Any) -> None:
    if span is None:
        return
    try:
        span.set_attribute(key, _clean(value))
    except Exception:  # noqa: BLE001 — телеметрия не должна ломать запрос
        pass


class _NoopSpan:
    """Заглушка, чтобы код вокруг спанов не проверял `enabled()`."""

    def set_attribute(self, key: str, value: Any) -> None:  # noqa: ARG002
        return None

    def record_exception(self, exception: BaseException) -> None:  # noqa: ARG002
        return None

    def set_status(self, *args: Any, **kwargs: Any) -> None:  # noqa: ARG002
        return None

    def add_event(self, *args: Any, **kwargs: Any) -> None:  # noqa: ARG002
        return None


def init_tracing(project_name: str | None = None) -> bool:
    """Включить экспорт трейсов в Phoenix. Идемпотентно.

    Без этого вызова (или при `PHOENIX_ENABLED=0`) спаны не создаются и
    Phoenix ничего не получает — контейнер остаётся пустым, хотя само
    приложение продолжает работать.

    Возвращает True, если трейсинг активен. Ошибки импорта/подключения не
    пробрасываются: приложение должно стартовать и без Phoenix.
    """
    global _TRACER, _PROVIDER, _ENABLED
    if _ENABLED:
        return True
    if not _env_bool("PHOENIX_ENABLED", False):
        return False
    if trace is None:
        print(">>> PHOENIX: opentelemetry-api не установлен — трейсинг выключен")
        return False

    try:
        from phoenix.otel import register
    except Exception as exc:  # noqa: BLE001
        print(f">>> PHOENIX: пакет arize-phoenix-otel недоступен: {exc}")
        return False

    endpoint = _otlp_http_endpoint(
        os.getenv("PHOENIX_COLLECTOR_ENDPOINT")
        or os.getenv("PHOENIX_ENDPOINT")
        or "http://127.0.0.1:6006"
    )
    project = project_name or os.getenv("PHOENIX_PROJECT_NAME", "drug-llm")

    # Таймаут экспорта увеличен на случай медленного CPU: дефолтные 30 с
    # могут истекать при экспорте большой пачки спанов. Пользователь может
    # переопределить стандартной переменной OTel.
    os.environ.setdefault("OTEL_BSP_EXPORT_TIMEOUT", "60000")

    try:
        # Phoenix в Docker слушает OTLP по HTTP на 6006, поэтому транспорт
        # задаём явно: иначе `register` берёт gRPC и стучится не в тот порт.
        # batch=True — не держать запрос пользователя на экспорте спанов.
        #
        # auto_instrument=True включает ВСЁ, включая FastAPI/Starlette: тогда
        # в проекте появляются спаны GET /ui_lg, /static/* и 404 — они не про
        # качество ответа и только зашумливают дашборд. По умолчанию оставляем
        # только LangChain (спаны LLM), а turn/node.* создаём сами через span().
        instrument_http = _env_bool("PHOENIX_INSTRUMENT_HTTP", False)
        provider = register(
            project_name=project,
            endpoint=endpoint,
            protocol="http/protobuf",
            batch=True,
            auto_instrument=instrument_http,
        )
    except Exception as exc:  # noqa: BLE001
        print(f">>> PHOENIX: register не удался ({endpoint}): {exc}")
        return False

    if not instrument_http:
        try:
            from openinference.instrumentation.langchain import LangChainInstrumentor

            LangChainInstrumentor().instrument(tracer_provider=provider)
            print(">>> PHOENIX: HTTP-спаны выключены (PHOENIX_INSTRUMENT_HTTP=0)")
        except Exception as exc:  # noqa: BLE001
            print(f">>> PHOENIX: LangChain-инструментация недоступна: {exc}")

    _PROVIDER = provider
    _TRACER = trace.get_tracer("drug_llm")
    _ENABLED = True
    print(f">>> PHOENIX: трейсинг включён project={project} endpoint={endpoint}")
    return True


def shutdown_tracing(timeout_millis: int = 5000) -> None:
    """Дослать накопленные спаны и выключить трейсинг. Идемпотентно.

    Нужен в короткоживущих процессах (eval): BatchSpanProcessor иначе
    теряет последнюю пачку при выходе.
    """
    global _TRACER, _PROVIDER, _ENABLED
    provider = _PROVIDER
    _PROVIDER = None
    _TRACER = None
    _ENABLED = False
    if provider is None:
        return
    try:
        provider.force_flush(timeout_millis)
    except Exception:  # noqa: BLE001 — телеметрия не должна ломать выход
        pass
    try:
        provider.shutdown()
    except Exception:  # noqa: BLE001
        pass


def enabled() -> bool:
    return _ENABLED


@contextmanager
def span(name: str, **attributes: Any) -> Iterator[Any]:
    """Спан с атрибутами. Без Phoenix — no-op."""
    if not _ENABLED or _TRACER is None:
        yield _NoopSpan()
        return

    with _TRACER.start_as_current_span(name) as current:
        for key, value in attributes.items():
            _set(current, key, value)
        yield current


def _summarize_input(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Безопасно вытащить вопрос/ключи из аргументов узла."""
    summary: dict[str, Any] = {}
    if args and isinstance(args[0], dict):
        state = args[0]
        summary["node.input.keys"] = sorted(state)
        question = state.get("question")
        if isinstance(question, str):
            summary["node.input.question"] = question
    elif args:
        summary["node.input.type"] = type(args[0]).__name__
    if kwargs:
        summary["node.input.kwargs"] = sorted(kwargs)
    return summary


def _set_result_attributes(current: Any, name: str, result: Any) -> None:
    """Добавить к спану то, что полезно видеть в Phoenix."""
    if not isinstance(result, dict):
        _set(current, "node.output", result)
        return

    _set(current, "node.output.keys", sorted(result))
    if "outcome" in result:
        _set(current, "turn.outcome", result["outcome"])

    if name == "node.extract":
        _set(current, "ner.entities", result.get("entities") or [])
        _set(current, "ner.relation_types", result.get("relation_types") or [])
    elif name == "node.retrieve":
        chunks = result.get("chunks") or []
        _set(current, "rag.chunks", len(chunks))
        _set(
            current,
            "rag.documents",
            sorted({getattr(chunk, "document", "") for chunk in chunks} - {""}),
        )
    elif name == "node.generate":
        answer = result.get("draft")
        _set(current, "answer.chars", len(getattr(answer, "text", None) or ""))
    elif name == "node.grade":
        verdict = result.get("verdict")
        if verdict is not None:
            _set(current, "grader.verdict", getattr(verdict, "verdict", ""))
            _set(current, "grader.reason", getattr(verdict, "reason", ""))
            _set(current, "grader.search_query", getattr(verdict, "search_query", ""))
    elif name == "node.web_search":
        _set(current, "web.context_chars", len(result.get("web_context") or ""))
    elif name == "node.generate_web":
        answer = result.get("answer")
        _set(current, "answer.chars", len(getattr(answer, "text", None) or ""))


def traced(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Декоратор узла: спан + атрибуты входа/выхода.

    Оборачивает и sync-, и async-функции. Исключение записывается в спан и
    пробрасывается дальше — граф должен вести себя как раньше.
    """

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                with span(name, **{"node.name": name}) as current:
                    for key, value in _summarize_input(args, kwargs).items():
                        _set(current, key, value)
                    try:
                        result = await fn(*args, **kwargs)
                    except Exception as exc:
                        current.record_exception(exc)
                        if Status is not None and StatusCode is not None:
                            current.set_status(Status(StatusCode.ERROR, str(exc)))
                        raise
                    _set_result_attributes(current, name, result)
                    return result

            return async_wrapper

        @functools.wraps(fn)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            with span(name, **{"node.name": name}) as current:
                for key, value in _summarize_input(args, kwargs).items():
                    _set(current, key, value)
                try:
                    result = fn(*args, **kwargs)
                except Exception as exc:
                    current.record_exception(exc)
                    if Status is not None and StatusCode is not None:
                        current.set_status(Status(StatusCode.ERROR, str(exc)))
                    raise
                _set_result_attributes(current, name, result)
                return result

        return sync_wrapper

    return decorator


def record_llm_usage(response: Any, role: str = "llm") -> None:
    """Записать токены из ответа LangChain в текущий спан.

    OpenInference обычно делает это сам, но `usage_metadata` у ChatOpenAI
    зависит от версии. Дублирование дешёвое: атрибуты видны на спане узла.
    """
    if not _ENABLED or trace is None:
        return
    current = trace.get_current_span()
    if current is None:
        return

    _set(current, "llm.role", role)

    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        for source, target in (
            ("input_tokens", "llm.input_tokens"),
            ("output_tokens", "llm.output_tokens"),
            ("total_tokens", "llm.total_tokens"),
        ):
            if usage.get(source) is not None:
                _set(current, target, usage[source])

    metadata = getattr(response, "response_metadata", None)
    if isinstance(metadata, dict):
        for source, target in (
            ("prompt_eval_count", "llm.input_tokens"),
            ("eval_count", "llm.output_tokens"),
        ):
            if metadata.get(source) is not None:
                _set(current, target, metadata[source])
        # OpenAI/OpenRouter кладут токены в token_usage.
        token_usage = metadata.get("token_usage")
        if isinstance(token_usage, dict):
            for source, target in (
                ("prompt_tokens", "llm.input_tokens"),
                ("completion_tokens", "llm.output_tokens"),
                ("total_tokens", "llm.total_tokens"),
            ):
                if token_usage.get(source) is not None:
                    _set(current, target, token_usage[source])
        model = metadata.get("model") or metadata.get("model_name")
        if model:
            _set(current, "llm.model", model)


__all__ = [
    "TokenUsage",
    "UsageCallbackHandler",
    "collect_tokens",
    "enabled",
    "init_tracing",
    "record_llm_usage",
    "shutdown_tracing",
    "span",
    "traced",
]
