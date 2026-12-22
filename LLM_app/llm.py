# LLM_app/llm.py

"""
Единая точка создания модели для всех ролей: main / extract / grader.

Все роли ходят в OpenAI-совместимый API через ChatOpenAI. Провайдер
выбирается строкой `LLM_PROVIDER` в .env:

  * openrouter — OpenRouter (OPENROUTER_*);
  * groq       — Groq (GROQ_*);
  * custom     — любой OpenAI-совместимый endpoint (LLM_API_* / LLM_MODEL*).

Флаг `LLM_NEMOTRON` (по умолчанию True) перекрывает `LLM_PROVIDER` и
переводит все роли LLM на бесплатную Nemotron в OpenRouter (см. блок ниже):
это и чат, и RAG-шаги (`#1 extract_query`, `#4 generate`, `#5 grade`,
`#9 generate_web`). `LLM_NEMOTRON=False` возвращает обычный выбор провайдера.

Длина ответа задаётся `max_tokens` (с явным лимитом на роль или через
множитель `LLM_API_PREDICT_MULTIPLIER`). RAG-эмбеддинги считаются локально
(`intfloat/multilingual-e5-large`) и к провайдеру LLM не относятся.
"""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv

from .net import httpx_transport_kwargs
from .observability import UsageCallbackHandler

# override=True: .env — источник истины. Иначе унаследованные от родительского
# процесса старые значения (например, отозванный OPENROUTER_API_KEY) не
# перекрываются и приводят к 401, хотя в .env лежит валидный ключ.
load_dotenv(override=True)


def _env_int(name: str, default: int) -> int:
    try:
        return int(str(os.getenv(name, default)).strip())
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(str(os.getenv(name, default)).strip())
    except (TypeError, ValueError):
        return default


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


# --- Быстрый переключатель на бесплатную Nemotron (OpenRouter) ---------------
# LLM_NEMOTRON (по умолчанию True) принудительно переводит провайдера и все
# роли LLM (включая RAG-шаги) на OpenRouter с моделью LLM_NEMOTRON_MODEL
# (по умолчанию бесплатная Nemotron). При этом игнорируются LLM_PROVIDER,
# LLM_MODEL* и DeepSeek-расширения LLM_API_EXTRA_BODY*; адрес и ключ берутся
# из OPENROUTER_*. RAG-эмбеддинги остаются локальными (e5), модель-судья
# eval этим флагом не меняется.
# LLM_NEMOTRON=False возвращает обычную схему LLM_PROVIDER.
NEMOTRON_OVERRIDE = _env_flag("LLM_NEMOTRON", True)
NEMOTRON_MODEL = (
    os.getenv("LLM_NEMOTRON_MODEL") or "nvidia/nemotron-3.5-super-vl:free"
).strip()


# --- Провайдер LLM -----------------------------------------------------------
# openrouter    — OpenAI-совместимый API OpenRouter;
# groq          — OpenAI-совместимый API Groq;
# custom        — любой OpenAI-совместимый endpoint (DeepSeek, Mistral,
#                 Cerebras, Together, self-hosted vLLM и т.п.).
# Переключение одной строкой в .env: LLM_PROVIDER=custom.
#
# Адрес/ключ/модели вынесены в LLM_API_BASE_URL, LLM_API_KEY, LLM_MODEL*,
# поэтому смена API-провайдера не требует правок кода. У openrouter/groq
# остаются свои префиксы переменных.
LLM_PROVIDER = (
    "openrouter"
    if NEMOTRON_OVERRIDE
    else (os.getenv("LLM_PROVIDER") or "custom").strip().lower()
)

_API_PREFIX = {
    "groq": "GROQ",
    "openrouter": "OPENROUTER",
}.get(LLM_PROVIDER, "LLM_API")

_API_DEFAULTS = {
    "groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    "openrouter": ("https://openrouter.ai/api/v1", "nvidia/nemotron-3.5-super-vl:free"),
}
_API_DEFAULT_BASE, _API_DEFAULT_MODEL = _API_DEFAULTS.get(
    LLM_PROVIDER, ("", "")
)

# Для custom имена переменных не "<PREFIX>_MODEL", а короткие LLM_MODEL*.
_CUSTOM_ENV_NAMES = {
    "BASE_URL": "LLM_API_BASE_URL",
    "API_KEY": "LLM_API_KEY",
    "MODEL": "LLM_MODEL",
    "MODEL_EXTRACT": "LLM_MODEL_EXTRACT",
    "MODEL_GRADER": "LLM_MODEL_GRADER",
}


def _api_env(name: str, default: str = "") -> str:
    """Переменная активного API-провайдера (GROQ_*, OPENROUTER_* или LLM_*)."""
    if _API_PREFIX == "LLM_API":
        env_name = _CUSTOM_ENV_NAMES.get(name, f"LLM_API_{name}")
    else:
        env_name = f"{_API_PREFIX}_{name}"
    return os.getenv(env_name) or default


API_BASE_URL = _api_env("BASE_URL", _API_DEFAULT_BASE).rstrip("/")
API_KEY = _api_env("API_KEY") or (
    # Старое написание openrouter_api_key встречается в чужих .env.
    (os.getenv("OPENROUTER_API_KEY") or os.getenv("openrouter_api_key") or "")
    if _API_PREFIX == "OPENROUTER"
    else ""
)
API_MODEL = _api_env("MODEL", _API_DEFAULT_MODEL)
if NEMOTRON_OVERRIDE:
    # Флаг перекрывает ролевые модели: все роли идут в одну бесплатную модель.
    API_MODEL = API_MODEL_EXTRACT = API_MODEL_GRADER = NEMOTRON_MODEL
else:
    API_MODEL_EXTRACT = _api_env("MODEL_EXTRACT") or API_MODEL
    API_MODEL_GRADER = _api_env("MODEL_GRADER") or API_MODEL

# response_format=json_object для API. Некоторые free-модели его не
# поддерживают — тогда LLM_API_JSON_MODE=0, а парсеры (#1/#5) уже терпимы
# к не-JSON-ответу.
API_JSON_MODE = str(os.getenv("LLM_API_JSON_MODE", "1")).strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
API_MAX_RETRIES = _env_int("LLM_API_MAX_RETRIES", 3)
API_TEMPERATURE = _env_float("LLM_API_TEMPERATURE", 0.2)
# Reasoning-модели (Nemotron и т.п.) тратят max_tokens на «размышления»,
# поэтому для API бюджет умножается. Точные значения можно задать явно:
# <PROVIDER>_MAX_TOKENS / _EXTRACT / _GRADER.
API_PREDICT_MULTIPLIER = _env_float("LLM_API_PREDICT_MULTIPLIER", 6.0)

# Базовые лимиты ролей, если явный *_MAX_TOKENS не задан.
_DEFAULT_NUM_PREDICT = {"main": 1500, "extract": 300, "grader": 200}


def _api_max_tokens(role: str, num_predict: int) -> int:
    role_env = {
        "extract": f"{_API_PREFIX}_MAX_TOKENS_EXTRACT",
        "grader": f"{_API_PREFIX}_MAX_TOKENS_GRADER",
    }.get(role)
    override = (os.getenv(role_env) if role_env else None) or os.getenv(
        f"{_API_PREFIX}_MAX_TOKENS"
    )
    if override:
        try:
            value = int(str(override).strip())
        except ValueError:
            value = 0
        if value > 0:
            return value
    return max(num_predict, int(num_predict * API_PREDICT_MULTIPLIER))


def _api_extra_body(role: str) -> dict:
    """Доп. поля тела запроса: LLM_API_EXTRA_BODY_<ROLE> или LLM_API_EXTRA_BODY.

    JSON-объект для провайдерских расширений, которых нет в стандартном
    OpenAI-протоколе: режим мышления DeepSeek
    ({"thinking": {"type": "disabled"}} или {"reasoning_effort": "low"}),
    reasoning у OpenRouter и т.п. Пустое значение — ничего не отправляем.

    При LLM_NEMOTRON=True (по умолчанию) DeepSeek-поля LLM_API_EXTRA_BODY*
    игнорируются (OpenRouter на них может ответить 400), вместо них читаются
    OPENROUTER_EXTRA_BODY_<ROLE> / OPENROUTER_EXTRA_BODY.
    """
    if NEMOTRON_OVERRIDE:
        role_env = f"OPENROUTER_EXTRA_BODY_{role.upper()}"
        common_env = "OPENROUTER_EXTRA_BODY"
    else:
        role_env = f"LLM_API_EXTRA_BODY_{role.upper()}"
        common_env = "LLM_API_EXTRA_BODY"
    raw = (
        os.getenv(role_env)
        or os.getenv(common_env)
        or ""
    ).strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except ValueError:
        print(
            f">>> LLM({role}): LLM_API_EXTRA_BODY* — не JSON, поле пропущено: "
            f"{raw[:60]}"
        )
        return {}
    if not isinstance(data, dict):
        print(
            f">>> LLM({role}): LLM_API_EXTRA_BODY* должен быть JSON-объектом, "
            f"получено {type(data).__name__} — пропущено"
        )
        return {}
    return data


def _api_model_for(role: str) -> str:
    if role == "extract":
        return API_MODEL_EXTRACT
    if role == "grader":
        return API_MODEL_GRADER
    return API_MODEL


def _make_api_llm(
    model: str,
    *,
    num_predict: int,
    json_mode: bool = False,
    temperature: float | None = None,
    role: str = "llm",
):
    """Модель через OpenAI-совместимый API (OpenRouter / Groq / custom).

    Длина ответа — `max_tokens`. JSON-режим задаётся через response_format;
    если модель его не поддерживает, включается LLM_API_JSON_MODE=0.
    """
    try:
        from langchain_openai import ChatOpenAI
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"LLM_PROVIDER={LLM_PROVIDER}, но пакет langchain-openai не установлен. "
            "Установите: pip install -r requirements.txt"
        ) from exc

    if not API_KEY:
        key_hint = (
            "LLM_API_KEY"
            if _API_PREFIX == "LLM_API"
            else f"{_API_PREFIX}_API_KEY"
        )
        raise RuntimeError(
            f"LLM_PROVIDER={LLM_PROVIDER}, но не задан {key_hint} в .env"
            + (
                " (или openrouter_api_key)"
                if _API_PREFIX == "OPENROUTER"
                else ""
            )
        )
    if not API_BASE_URL:
        raise RuntimeError(
            f"LLM_PROVIDER={LLM_PROVIDER}, но не задан LLM_API_BASE_URL в .env "
            "(например https://api.deepseek.com/v1)"
        )

    max_tokens = _api_max_tokens(role, num_predict)
    kwargs: dict = {
        "model": model,
        "base_url": API_BASE_URL,
        "api_key": API_KEY,
        "max_tokens": max_tokens,
        "temperature": API_TEMPERATURE if temperature is None else temperature,
        "max_retries": API_MAX_RETRIES,
        "callbacks": [UsageCallbackHandler()],
    }
    # extra_body уходит в тело запроса как есть: там и response_format, и
    # провайдерские расширения (режим мышления). Именно extra_body, а не
    # model_kwargs: langchain ругается, когда стандартное поле вроде
    # reasoning_effort приходит через model_kwargs.
    body: dict = dict(_api_extra_body(role))
    if json_mode and API_JSON_MODE:
        body["response_format"] = {"type": "json_object"}
    if body:
        kwargs["extra_body"] = body

    # OpenRouter рекомендует (не требует) атрибуцию приложения. Чужим
    # провайдерам (Groq) такие заголовки не нужны.
    headers: dict[str, str] = {}
    if _API_PREFIX == "OPENROUTER":
        site = os.getenv("OPENROUTER_SITE_URL")
        app_name = os.getenv("OPENROUTER_APP_NAME")
        if site:
            headers["HTTP-Referer"] = site
        if app_name:
            headers["X-Title"] = app_name
    if headers:
        kwargs["default_headers"] = headers

    # httpx-клиенты, которые langchain-openai передаёт в openai SDK. Нужны,
    # чтобы принудительно ходить по IPv4, когда IPv6-маршрут есть, но не
    # работает (см. LLM_app/net.py): иначе каждый вызов +21 с таймаута.
    transport_kwargs = httpx_transport_kwargs()
    if transport_kwargs:
        try:
            import httpx

            kwargs["http_client"] = httpx.Client(
                transport=httpx.HTTPTransport(**transport_kwargs)
            )
            kwargs["http_async_client"] = httpx.AsyncClient(
                transport=httpx.AsyncHTTPTransport(**transport_kwargs)
            )
        except Exception as exc:  # noqa: BLE001 — не критично, работаем как раньше
            print(f">>> LLM({role}): IPv4-транспорт не создан: {exc}")
            kwargs.pop("http_client", None)
            kwargs.pop("http_async_client", None)

    print(
        f">>> LLM({role}): provider={LLM_PROVIDER} model={model} "
        f"max_tokens={max_tokens} json={json_mode and API_JSON_MODE}"
        + (f" extra={sorted(body)}" if body else "")
    )
    try:
        return ChatOpenAI(**kwargs)
    except (TypeError, ValueError) as exc:
        # Старая/другая версия langchain-openai могла не принять какой-то
        # необязательный kwarg. Без модели работать нельзя, поэтому убираем
        # только необязательные вещи и пробуем ещё раз.
        for key in ("http_client", "http_async_client", "extra_body", "default_headers"):
            if key in kwargs:
                kwargs.pop(key)
                print(f">>> LLM({role}): {key} не поддержан — пропущен ({exc})")
        return ChatOpenAI(**kwargs)


# --- Экземпляры на роль ---
main_llm = _make_api_llm(
    _api_model_for("main"),
    num_predict=_DEFAULT_NUM_PREDICT["main"],
    role="main",
)
extract_llm = _make_api_llm(
    _api_model_for("extract"),
    num_predict=_DEFAULT_NUM_PREDICT["extract"],
    json_mode=True,
    temperature=0,
    role="extract",
)
grader_llm = _make_api_llm(
    _api_model_for("grader"),
    num_predict=_DEFAULT_NUM_PREDICT["grader"],
    json_mode=True,
    temperature=0,
    role="grader",
)

MODELS_IN_USE = sorted({API_MODEL, API_MODEL_EXTRACT, API_MODEL_GRADER})
print(
    f">>> LLM: provider={LLM_PROVIDER} base={API_BASE_URL} "
    f"models={MODELS_IN_USE}"
    + (" (LLM_NEMOTRON=True)" if NEMOTRON_OVERRIDE else "")
)


# ---------------------------------------------------------------------------
# Сериализация вызовов LLM — ДВА уровня
#
# Уровень 1 (llm_slot): «один LLM-вызов за раз» при LLM_MAX_CONCURRENT=1.
#
# Уровень 2 (request_slot): «один запрос за раз» при LLM_REQUESTS_CONCURRENT=1.
# Запрос к пайплайну — это 3-5 LLM-вызовов (разбор вопроса → генерация →
# градер → [веб] → генерация). request_slot пропускает шаги одного запроса
# подряд (FIFO), не давая вклиниться чужому разбору/градеру.
#
# LLM_REQUESTS_CONCURRENT=0 отключает уровень 2.
# ---------------------------------------------------------------------------
LLM_MAX_CONCURRENT = max(1, _env_int("LLM_MAX_CONCURRENT", 1))

# 1 — запросы выполняются по одному целиком; 0 — только постановочная
# сериализация отдельных вызовов (llm_slot), шаги запросов перемешиваются.
LLM_REQUESTS_CONCURRENT = _env_int("LLM_REQUESTS_CONCURRENT", 1)

_slot: asyncio.Semaphore | None = None
_request_slot: asyncio.Semaphore | None = None
_requests_waiting = 0                       # диагностика: сколько ждут очереди


def _sem() -> asyncio.Semaphore:
    global _slot
    if _slot is None:                     # лениво: не привязываемся к loop
        _slot = asyncio.Semaphore(LLM_MAX_CONCURRENT)
    return _slot


def _req_sem() -> asyncio.Semaphore | None:
    """Семафор запросов или None, если уровень 2 выключен (<=0)."""
    global _request_slot
    if LLM_REQUESTS_CONCURRENT <= 0:
        return None
    if _request_slot is None:             # лениво: не привязываемся к loop
        _request_slot = asyncio.Semaphore(LLM_REQUESTS_CONCURRENT)
    return _request_slot


@asynccontextmanager
async def llm_slot(role: str = "llm"):
    """Один LLM-запрос за раз при LLM_MAX_CONCURRENT=1.

    Границы: слот берётся на ОДИН вызов и отпускается между шагами
    пайплайна. Упорядочивание шагов внутри запроса — задача request_slot.
    """
    async with _sem():
        yield


@asynccontextmanager
async def request_slot(label: str = "req"):
    """Атомарность запроса: пока один запрос идёт по пайплайну, шаги другого ждут.

    Вызывать не вокруг отправки текста клиенту, а только вокруг вычислений:
    медленный WebSocket не должен держать очередь остальных запросов.
    """
    global _requests_waiting
    sem = _req_sem()
    if sem is None:                       # уровень 2 выключен в конфиге
        yield
        return

    queued = sem.locked()
    if queued:
        _requests_waiting += 1
        print(
            f">>> LLM: запрос {label} в очереди "
            f"(параллельно {LLM_REQUESTS_CONCURRENT}, ждут {_requests_waiting})"
        )
    try:
        await sem.acquire()
    finally:
        # Счётчик ждущих снимаем и при отмене: слот в этом случае не получен,
        # освобождать нечего, но диагностика не должна «залипать».
        if queued and _requests_waiting:
            _requests_waiting -= 1

    try:
        yield
    finally:
        sem.release()
