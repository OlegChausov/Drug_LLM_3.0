# eval/judge.py

"""
LLM-судья eval: любой OpenAI-совместимый chat/completions API.

Модель судьи задаётся через EVAL_JUDGE_MODEL (или --judge-model) и должна
быть ДРУГОГО семейства, чем генератор: иначе оценка предвзятая. В коде имени
модели по умолчанию нет.

Зачем отдельный клиент, а не ChatOpenAI:
    * нужен один запрос со стримингом и JSON-ответом, без LangChain;
    * нужны повторы на 429/5xx с учётом Retry-After/retryDelay;
    * дешёвый ping() до старта стадии judge.

Судья — вспомогательный слой. Градер, маршрут, `missing`, формат и цитаты
считаются кодом (evaluators.py) и от качества судьи не зависят.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from typing import Any

import httpx

from LLM_app.net import httpx_transport_kwargs

# Статусы, при которых имеет смысл повторить запрос (429 — лимит free-тира).
_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}

DEFAULT_API_URL = "https://openrouter.ai/api/v1/chat/completions"


def _retry_delay(
    response: httpx.Response,
    body: str,
    attempt: int,
    backoff_s: float,
) -> float:
    """Пауза перед повтором: Retry-After → retryDelay из тела → экспонента."""
    delay = 0.0
    header = (response.headers.get("retry-after") or "").strip()
    if header:
        try:
            delay = float(header)
        except ValueError:
            delay = 0.0
    if delay <= 0 and body:
        # Google кладёт задержку в тело: "retryDelay": "12s".
        match = re.search(r'"retryDelay"\s*:\s*"?(\d+(?:\.\d+)?)s', body)
        if match:
            delay = float(match.group(1))
    if delay <= 0:
        delay = backoff_s * (2 ** (attempt - 1))
    return min(max(delay, 1.0), 180.0)


JUDGE_PROMPT = """\
Ты — строгий проверяющий качества ответов медицинского ассистента.
Оцени ОТВЕТ по трём шкалам от 0.0 до 1.0 и верни ТОЛЬКО валидный JSON.

Шкалы:
- faithfulness: все конкретные факты в ОТВЕТЕ (дозы, эффекты, взаимодействия,
  противопоказания, адреса) подтверждаются ИСТОЧНИКАМИ. Общие медицинские
  определения допустимы. Если факт противоречит источникам — 0.
- relevance: ОТВЕТ отвечает именно на ВОПРОС, а не на соседний.
- completeness: ОТВЕТ покрывает вопрос целиком, а не одну его часть.

Особые случаи:
- приветствие, благодарность, «кто ты» — faithfulness=1.0, relevance=1.0;
- честный отказ при пустых источниках — faithfulness=1.0, relevance=0.5,
  completeness=0.0;
- не оценивай стиль, длину, вежливость и наличие дисклеймера.

Формат ответа:
{{"faithfulness": 0.0, "relevance": 0.0, "completeness": 0.0,
  "grounded": true, "reason": "до 20 слов"}}

=== ВОПРОС ===
{question}

=== ИСТОЧНИКИ ===
{sources}

=== ОТВЕТ ===
{answer}

=== JSON ===
"""


@dataclass(slots=True)
class JudgeScores:
    faithfulness: float | None = None
    relevance: float | None = None
    completeness: float | None = None
    grounded: bool | None = None
    reason: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error and self.faithfulness is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "faithfulness": self.faithfulness,
            "relevance": self.relevance,
            "completeness": self.completeness,
            "grounded": self.grounded,
            "reason": self.reason,
            "error": self.error,
        }


def _json_object(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    start = raw.find("{")
    if start == -1:
        return {}
    end = raw.rfind("}")
    candidates = []
    if end > start:
        candidates.append(raw[start : end + 1])
    first = raw.find("}", start)
    if first != -1:
        candidates.append(raw[start : first + 1])
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(data, dict):
            return data
    return {}


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, number))


def _bool_or_none(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes", "1", "да"):
            return True
        if lowered in ("false", "no", "0", "нет"):
            return False
    return None


def _truncate(text: str, limit: int) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + "…"


def _regex_scores(text: str) -> dict[str, Any]:
    """Достать шкалы из обрезанного JSON (модель не успела закрыть скобку)."""
    data: dict[str, Any] = {}
    for name in ("faithfulness", "relevance", "completeness"):
        match = re.search(rf'"{name}"\s*:\s*([0-9.]+)', text or "")
        if match:
            data[name] = match.group(1)
    grounded = re.search(r'"grounded"\s*:\s*(true|false)', text or "", re.IGNORECASE)
    if grounded:
        data["grounded"] = grounded.group(1).lower() == "true"
    return data


class Judge:
    """LLM-судья через OpenAI-совместимый API."""

    def __init__(
        self,
        model: str,
        *,
        api_url: str = "",
        api_key: str = "",
        num_predict: int = 400,
        timeout: float = 1800.0,
        context_max_chars: int = 5000,
        web_context_max_chars: int = 0,
        answer_max_chars: int = 3000,
        json_mode: bool = True,
        max_retries: int = 5,
        retry_backoff_s: float = 30.0,
    ) -> None:
        self.model = model
        self.api_url = (api_url or DEFAULT_API_URL).rstrip("/")
        self.api_key = api_key
        self.num_predict = num_predict
        self.timeout = timeout
        self.context_max_chars = context_max_chars
        # Отдельный бюджет на веб-источники: иначе длинные RAG-чанки
        # вытесняют их при общей обрезке и судья ставит faithfulness=0
        # ответам, которые на самом деле опираются на веб.
        self.web_context_max_chars = (
            web_context_max_chars
            if web_context_max_chars and web_context_max_chars > 0
            else context_max_chars
        )
        self.answer_max_chars = answer_max_chars
        self.json_mode = json_mode
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_s = max(1.0, float(retry_backoff_s))

    def _sources(self, context: str, web_context: str) -> str:
        parts = []
        if context.strip():
            parts.append(
                "ИНСТРУКЦИИ:\n"
                + _truncate(context.strip(), self.context_max_chars)
            )
        if web_context.strip():
            parts.append(
                "ВЕБ-ИСТОЧНИКИ:\n"
                + _truncate(web_context.strip(), self.web_context_max_chars)
            )
        return "\n\n".join(parts) or "(источников нет)"

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    async def _stream(self, prompt: str) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "temperature": 0,
            "max_tokens": self.num_predict,
        }
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        parts: list[str] = []
        async with httpx.AsyncClient(
            timeout=self.timeout,
            transport=httpx.AsyncHTTPTransport(**httpx_transport_kwargs()),
        ) as client:
            async with client.stream(
                "POST",
                self.api_url,
                json=payload,
                headers=self._headers(),
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        piece = delta.get("content")
                        if piece:
                            parts.append(str(piece))
        return "".join(parts)

    async def _complete(self, prompt: str) -> str:
        """Стриминг с повторами на 429/5xx: free-тир жёстко лимитирует RPM."""
        attempts = self.max_retries + 1
        for attempt in range(1, attempts + 1):
            try:
                return await self._stream(prompt)
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status not in _RETRYABLE_STATUS or attempt >= attempts:
                    raise
                try:
                    await exc.response.aread()
                    body = exc.response.text
                except Exception:  # noqa: BLE001 — тело могло не сохраниться
                    body = ""
                delay = _retry_delay(
                    exc.response, body, attempt, self.retry_backoff_s
                )
                print(
                    f">>> JUDGE: HTTP {status}, повтор {attempt}/{attempts - 1} "
                    f"через {delay:.0f} с",
                    flush=True,
                )
                await asyncio.sleep(delay)
            except httpx.TransportError as exc:
                if attempt >= attempts:
                    raise
                delay = min(self.retry_backoff_s * (2 ** (attempt - 1)), 180.0)
                print(
                    f">>> JUDGE: сеть ({type(exc).__name__}), повтор "
                    f"{attempt}/{attempts - 1} через {delay:.0f} с",
                    flush=True,
                )
                await asyncio.sleep(delay)
        raise RuntimeError("judge: retry loop exhausted")

    async def ping(self) -> str | None:
        """Проверить доступность API-судьи. None — доступен.

        Дешёвый нестриминговый запрос: ловит 401/404/429 до того, как стадия
        judge потратит время на ошибки по каждому кейсу.
        """
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 8,
            "temperature": 0,
        }
        attempts = self.max_retries + 1
        for attempt in range(1, attempts + 1):
            try:
                async with httpx.AsyncClient(
                    timeout=min(self.timeout, 120.0),
                    transport=httpx.AsyncHTTPTransport(**httpx_transport_kwargs()),
                ) as client:
                    response = await client.post(
                        self.api_url,
                        json=payload,
                        headers=self._headers(),
                    )
                    response.raise_for_status()
                return None
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status not in _RETRYABLE_STATUS or attempt >= attempts:
                    return f"HTTP {status}: {exc.response.text[:200]}"
                delay = _retry_delay(
                    exc.response,
                    exc.response.text,
                    attempt,
                    self.retry_backoff_s,
                )
                print(
                    f">>> JUDGE: ping HTTP {status}, повтор "
                    f"{attempt}/{attempts - 1} через {delay:.0f} с",
                    flush=True,
                )
                await asyncio.sleep(delay)
            except httpx.TransportError as exc:
                if attempt >= attempts:
                    return f"{type(exc).__name__}: {exc}"
                delay = min(self.retry_backoff_s * (2 ** (attempt - 1)), 180.0)
                await asyncio.sleep(delay)
        return None

    async def score(
        self,
        *,
        question: str,
        context: str,
        answer: str,
        web_context: str = "",
    ) -> JudgeScores:
        prompt = JUDGE_PROMPT.format(
            question=_truncate(question, 1000),
            sources=self._sources(context, web_context),
            answer=_truncate(answer, self.answer_max_chars) or "(пусто)",
        )
        try:
            content = await self._complete(prompt)
        except Exception as exc:  # noqa: BLE001 — судья не должен валить прогон
            return JudgeScores(error=f"{type(exc).__name__}: {exc}")

        parsed = _json_object(content)
        if not parsed:
            # Ответ мог обрезаться по max_tokens: вытаскиваем шкалы регуляркой.
            parsed = _regex_scores(content)
        if not parsed:
            return JudgeScores(error=f"не JSON: {content[:200]!r}")

        return JudgeScores(
            faithfulness=_float_or_none(parsed.get("faithfulness")),
            relevance=_float_or_none(parsed.get("relevance")),
            completeness=_float_or_none(parsed.get("completeness")),
            grounded=_bool_or_none(parsed.get("grounded")),
            reason=str(parsed.get("reason") or "")[:300],
        )


__all__ = ["Judge", "JudgeScores"]
