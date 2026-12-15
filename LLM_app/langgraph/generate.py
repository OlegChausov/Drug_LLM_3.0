# LLM_app/langgraph/generate.py

"""
Блоки #4 и #9 схемы: генерация ответа.

    #4  Generate answer from RAG context   → generate(context)
    #9  Generate answer from web search    → generate_web(context, web_context, draft)

Почему в одном модуле: это один и тот же вызов модели с одним скелетом
промпта. Отличий два — откуда взялись источники и какую метку получит
сообщение (`source`). В двух файлах системный промпт пришлось бы держать
дважды, а два экземпляра одного текста расходятся через месяц правок.

    #4                                   #9
    ┌──────────────────────────┐         ┌──────────────────────────┐
    │ SYSTEM: SYSTEM_PROMPT    │         │ SYSTEM: SYSTEM_PROMPT    │
    │                          │         │ + WEB_RULES              │
    ├──────────────────────────┤         ├──────────────────────────┤
    │ HUMAN: === КОНТЕКСТ ===  │         │ HUMAN: === КОНТЕКСТ ===  │
    │ [1] Сертралин | Побочки  │         │ [1] Сертралин | Побочки  │
    │ <текст чанка>            │         │ === ЧЕРНОВИК ===         │
    │                          │         │ <ответ #4>               │
    │                          │         │ === ВЕБ-ИСТОЧНИКИ ===    │
    │                          │         │ [Источник 1] ... URL ... │
    │ === ИСТОРИЯ ДИАЛОГА ===  │         │ === ИСТОРИЯ ДИАЛОГА ===  │
    │ === ВОПРОС ===           │         │ === ВОПРОС ===           │
    │ === ОТВЕТ ===            │         │ === ОТВЕТ ===            │
    └──────────────────────────┘         └──────────────────────────┘
             source="generate"                   source="generate_web"

Почему #9 видит и чанки тоже: черновик #4 собрал их по графу и векторному
поиску, а градер признал ответ НЕПОЛНЫМ, но не ложным. Значит, найденное
верно — его просто мало. Если на второй генерации выбросить чанки и
отвечать только по вебу, ответ потеряет знания из инструкций, то есть
перестанет быть RAG-ответом. Поэтому у #9 два блока источников: чанки
(сжатые) и веб.

Почему черновик #4 приходит в #9 аргументом, а не из Context: в журнал
попадает только терминальное сообщение. Черновик — промежуточный продукт
маршрута, такой же как вердикт #5 и веб-контекст #7. Записать его в Context
значило бы закрыть ход до проверки: при падении #7/#9 в журнале остался бы
ответ, которого пользователь не видел, и его пришлось бы откатывать. Второй
путь — читать черновик из журнала — тоже не работает: `render()` исключает
текущий ход, поэтому #9 всё равно понадобился бы отдельный аргумент.
Дешевле пронести строку в переменной worker'а ровно на один ход.

Порядок блоков не случаен: вопрос стоит последним, что читает модель.
Перед ним — до шести чанков и три хода истории; если вопрос окажется в
середине, 4B-модель начнёт отвечать на историю. ЧЕРНОВИК стоит сразу после
КОНТЕКСТА: это «источники → что из них уже удалось сказать», а веб идёт
после как добавка.

Чего модуль не делает:
    * не пишет в Context: сообщение возвращается, записывает терминальный
      узел (правило «в журнал попадает только терминальное сообщение»);
    * не ходит в веб: `web_context` приходит готовым текстом из #7;
    * не проверяет ответ: это #5.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Awaitable, Callable

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from LLM_app.langgraph.context import Context
from LLM_app.langgraph.message import (
    AssistantMessage,
    chunks_block,
    clip_text,
    content_to_text,
)
from LLM_app.llm import llm_slot, main_llm
from LLM_app.observability import record_llm_usage


# --- Настройки #4/#9 --------------------------------------------------------
# Бюджет блока чанков в #4. Шесть чанков по ~800 символов — это ~1900 токенов
# на русском; вместе с историей и SYSTEM_PROMPT держим промпт компактным.
# Должен быть не меньше бюджета чанков в #4. Если градер видит более узкий
# блок, длинные чанки не входят в него целиком: проверять надо по тому же
# тексту, который видела модель.
GENERATE_CONTEXT_MAX_CHARS = int(os.getenv("GENERATE_CONTEXT_MAX_CHARS", "2600"))
# Бюджет веб-блока в #9: длинный веб-текст не должен вытеснять чанки и историю.
WEB_CONTEXT_MAX_CHARS = int(os.getenv("WEB_CONTEXT_MAX_CHARS", "3000"))
# Бюджет чанков в #9 — намеренно меньше, чем в #4: рядом лежит веб.
WEB_CHUNKS_MAX_CHARS = int(os.getenv("WEB_CHUNKS_MAX_CHARS", "1200"))
# Бюджет блока ЧЕРНОВИК в #9. Ответ #4 — 3–6 предложений, обычно 300–700
# символов; 1000 хватает с запасом и не вытесняет веб.
WEB_DRAFT_MAX_CHARS = int(os.getenv("WEB_DRAFT_MAX_CHARS", "1000"))


SYSTEM_PROMPT = """\
Ты — медицинский ассистент по лекарственным препаратам. Отвечай по-русски.

Как отвечать (важнее остальных правил):
- Не рассуждай вслух. Запрещены фразы «Хм», «Хорошо», «Пользователь
  спрашивает», «Мне нужно», «Сначала проверю», «Посмотрю», «Проверю».
- Не объясняй, как ты выбираешь ответ, и не пересказывай эти правила.
- Первое слово ответа — по существу вопроса.

Правила:
1. Источник фактов — блок "КОНТЕКСТ": фрагменты инструкций по применению и
   связи из графа знаний. Общие медицинские сведения (механизм действия,
   определение болезни) использовать можно.
2. Если вопрос не о лекарствах (приветствие, благодарность, "кто ты",
   светская беседа) — ответь коротко и предложи задать вопрос о препаратах.
   Правило 3 к таким репликам НЕ применяется: пустой КОНТЕКСТ здесь нормален.
3. Если вопрос медицинский, а в КОНТЕКСТЕ ответа нет — так и скажи:
   "В предоставленных источниках ответа нет" и предложи обратиться к врачу.
   Не додумывай.
4. Не заменяй консультацию специалиста: напоминай сверяться с инструкцией.
5. При признаках тяжёлой депрессии или суицидальных мыслях — направь к врачу,
   даже если контекст пуст.
6. Блок "ИСТОРИЯ ДИАЛОГА" нужен только чтобы понять, о чём речь в текущем
   вопросе ("а у него…", "а можно ли ещё…"). Факты из истории — не источник:
   если их нет в КОНТЕКСТЕ, не используй.
7. Не выдумывай дозировки, формы выпуска, названия аптек и адреса.
8. Отвечай коротко: 3–6 предложений, списком — если пунктов несколько.
   Короткая реплика (приветствие, благодарность) — 1–2 предложения.
   Не пересказывай вопрос и не начинай с "Конечно".
"""

# Добавка только для #9: правила 9–12 продолжают нумерацию базовых.
WEB_RULES = """\
9. В блоке "ВЕБ-ИСТОЧНИКИ" — результаты поиска в интернете. Используй их там,
   где не хватает КОНТЕКСТА. Если веб противоречит инструкции — верь инструкции.
10. В конце ответа перечисли URL источников, на которые опирался.
11. Блок "ЧЕРНОВИК" — предыдущая попытка ответа, признанная неполной. Сохрани
   из неё всё, что подтверждается КОНТЕКСТОМ, и добавь недостающее из
   ВЕБ-ИСТОЧНИКОВ. Если черновик расходится с КОНТЕКСТОМ — верь КОНТЕКСТУ.
12. На вопрос «где купить / есть ли в аптеке» отвечай только аптеками и
   адресами из ВЕБ-ИСТОЧНИКОВ. Название производителя (Лекфарм, КРКА,
   Нобель Илач, Сан фармасьютикалс и т.п.) — это НЕ аптека, не указывай его
   как место покупки. Если аптек в источниках нет — скажи, что список аптек
   не найден, и приведи URL. Фразу "в предоставленных источниках ответа нет"
   в #9 не пиши: веб-источники уже есть.
"""


# Модель иногда повторяет маркер из промпта или ставит "Ответ:" перед текстом.
_ECHO_RE = re.compile(r"^(?:={2,}\s*ОТВЕТ\s*={2,}|ОТВЕТ\s*:|Ответ\s*:)\s*", re.IGNORECASE)
# Некоторые сборки модели всё же кладут монолог в content, обрамляя его тегами
# <think>…</think>. Это не ответ: вырезаем блок целиком.
_THINK_OPEN_RE = re.compile(r"<think\b[^>]*>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think\s*>", re.IGNORECASE)

# Служебные строки промпта, которые слабая модель копирует в ответ дословно:
# «Готовый ответ:», «Готовый ответ пользователю, без рассуждений…», «Первое
# слово — по существу». Это не факты и не ответ — такие строки выкидываем
# целиком, иначе пользователь видит инструкцию вместо содержания.
_SERVICE_LINE_RE = re.compile(
    r"^(?:"
    r"готовый\s+ответ\s*:?\s*$"
    r"|готовый\s+ответ\s+пользователю"
    r"|сразу\s+готовый\s+ответ"
    r"|без\s+рассуждений"
    r"|не\s+рассуждай"
    r"|не\s+объясняй"
    r"|первое\s+слово"
    r"|(?:={2,}\s*[^=\n]{1,40}\s*={2,})"
    r")",
    re.IGNORECASE,
)

# Слова длиннее трёх букв: «где», «его», «в» — не в счёт, они есть в любом
# вопросе и дали бы ложное совпадение.
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall((text or "").lower()) if len(w) > 3}


def _strip_thinking(text: str) -> str:
    """Убрать <think>…</think>, если модель вставила рассуждения в content.

    Всё до последнего закрывающего тега — рассуждения; часть провайдеров
    отдаёт их отдельным полем, но при ошибке шаблона они попадают в content
    перед ответом. Открывающий/закрывающий тег без пары тоже убираем:
    пользователю не нужны служебные маркеры.
    """
    if _THINK_CLOSE_RE.search(text):
        text = _THINK_CLOSE_RE.split(text)[-1]
    text = _THINK_OPEN_RE.sub("", text)
    return _THINK_CLOSE_RE.sub("", text)


def _drop_service_lines(text: str) -> str:
    """Убрать строки, дословно скопированные из служебной части промпта.

    В отличие от `_strip_thinking`, это не про рассуждения, а про обвязку:
    «=== ОТВЕТ ===», «Готовый ответ:», «Первое слово — по существу».
    Пустые строки после вырезания схлопываем, чтобы ответ не начинался
    с провала.
    """
    kept: list[str] = []
    for line in text.split("\n"):
        if _SERVICE_LINE_RE.match(line.strip()):
            continue
        kept.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def _drop_question_echo(text: str, question: str) -> str:
    """Снять строки-вопросы, повторяющие вопрос пользователя.

    Слабая модель иногда начинает ответ с заголовка «Где купить X в Минске?»
    и только потом отвечает. В #4 такое ловит градер (#5), но у #9 проверки
    нет, поэтому чистим здесь. Снимаем только строку, которая кончается
    вопросительным знаком и делит с вопросом хотя бы два значимых слова:
    обычный вопрос внутри ответа («Что делать при передозировке?») остаётся.
    """
    lines = text.split("\n")
    while lines and _is_question_echo_line(lines[0], question):
        lines.pop(0)

    # Частая форма — вопрос и ответ в одной строке: «Где купить X? В аптеке
    # №1». Заголовок-вопрос снимаем, ответ после него оставляем.
    if lines:
        first = lines[0]
        mark = first.find("?")
        if mark != -1 and _is_question_echo_line(first[: mark + 1], question):
            rest = first[mark + 1 :].lstrip(" .—–-")
            if rest:
                lines[0] = rest
            else:
                lines.pop(0)

    return "\n".join(lines).strip()


def _is_question_echo_line(line: str, question: str) -> bool:
    stripped = line.strip()
    if not stripped.endswith("?"):
        return False
    return len(_content_words(stripped) & _content_words(question)) >= 2


def _clean_answer(text: str, question: str | None = None) -> str:
    """Убрать служебную обвязку, которую модель копирует из промпта.

    Привычки слабой модели: повторить "=== ОТВЕТ ===", начать с "Ответ:",
    дописать в конце ещё один заголовок блока, а то и целую служебную фразу
    («Готовый ответ пользователю, без рассуждений и пояснений…»). Всё это
    портит и ответ пользователю, и проверку #5. Отдельно снимаются теги
    <think> с монологом и повтор вопроса первой строкой.
    """
    text = _strip_thinking(text.replace("\r\n", "\n")).strip()
    for _ in range(3):
        trimmed = _ECHO_RE.sub("", text).strip()
        if trimmed == text:
            break
        text = trimmed

    text = _drop_service_lines(text)
    if question:
        text = _drop_question_echo(text, question)

    lines = text.split("\n")
    while lines and lines[-1].strip().startswith("==="):
        lines.pop()
    return "\n".join(lines).strip()


def _history_block(context: Context) -> str:
    """Блок "=== ИСТОРИЯ ДИАЛОГА ===" — закрытые ходы без текущего вопроса."""
    rendered = context.render(include_current=False).strip()
    return rendered or "(нет предыдущих ходов)"


def _compose(
    context: Context,
    web_context: str | None = None,
    draft: str | None = None,
) -> tuple[list[BaseMessage], dict[str, int]]:
    """Собрать сообщения и размеры блоков (для лога и тестов).

    `web_context is None` — это #4, иначе #9. Именно `is None`, а не пустая
    строка: пустой веб-контекст — ошибка маршрутизации, её ловит generate_web.

    `draft` учитывается только в #9 и может быть пустым: #4 умеет вернуть
    «ответа нет», и тогда блока ЧЕРНОВИК просто нет.

    Правила уходят отдельным SYSTEM-сообщением, а данные — HUMAN-сообщением.
    Раньше всё было одной строкой, и 1.7B принимала служебную фразу перед
    «=== ОТВЕТ ===» за начало ответа. Роль system модель копирует в разы
    реже, чем последние строки пользовательского текста.
    """
    question = context.question_text()
    history = _history_block(context)
    chunks = context.chunks_for_prompt()

    chunk_budget = WEB_CHUNKS_MAX_CHARS if web_context is not None else GENERATE_CONTEXT_MAX_CHARS
    context_block, included = chunks_block(chunks, chunk_budget)

    system = SYSTEM_PROMPT
    if web_context is not None:
        system = f"{SYSTEM_PROMPT}\n{WEB_RULES}"

    parts = [context_block]

    draft_chars = 0
    if web_context is not None and draft and draft.strip():
        header = "=== ЧЕРНОВИК (неполный) ==="
        # Как и у веба, лимит считается на блок целиком, вместе с заголовком.
        body_budget = max(0, WEB_DRAFT_MAX_CHARS - len(header) - 1)
        draft_block = f"{header}\n{clip_text(draft.strip(), body_budget)}"
        draft_chars = len(draft_block)
        parts.append(draft_block)

    web_chars = 0
    if web_context is not None:
        header = "=== ВЕБ-ИСТОЧНИКИ ==="
        # Лимит считается на весь блок, включая заголовок: иначе бюджет
        # «3000» превращался бы в 3022 и обещание в .env было бы неточным.
        body_budget = max(0, WEB_CONTEXT_MAX_CHARS - len(header) - 1)
        web_block = f"{header}\n{clip_text(web_context.strip(), body_budget)}"
        web_chars = len(web_block)
        parts.append(web_block)

    parts.append(f"=== ИСТОРИЯ ДИАЛОГА ===\n{history}")
    parts.append(f"=== ВОПРОС ===\n{question}")
    # Маркер — единственная затравка ответа. Никаких служебных фраз рядом:
    # именно их слабая модель и копировала в готовый ответ.
    parts.append("=== ОТВЕТ ===")

    human = "\n\n".join(parts)
    messages: list[BaseMessage] = [
        SystemMessage(content=system),
        HumanMessage(content=human),
    ]

    sizes = {
        "chunks": len(chunks),
        "included": included,
        "context": len(context_block),
        "draft": draft_chars,
        "history": len(history),
        "web": web_chars,
        "system": len(system),
        "prompt": len(system) + len(human),
    }
    return messages, sizes


def build_prompt(
    context: Context,
    web_context: str | None = None,
    draft: str | None = None,
) -> str:
    """Плоский текст промпта — без вызова модели. Нужен тестам и отладке."""
    messages, _ = _compose(context, web_context, draft)
    return "\n\n".join(str(m.content) for m in messages)


async def generate(context: Context) -> AssistantMessage:
    """#4: ответ по найденным чанкам.

    `context` — замороженный снимок #3 (`context(3)`): вопрос, история и
    чанки. Писать в него нельзя и не нужно — #4 возвращает черновик, а в
    журнал его кладёт терминальный узел после #5/#9. Исключения не гасятся:
    упавшая модель означает неудавшийся ход, и worker закроет его
    `AssistantMessage(text=None, source="error")`.
    """
    messages, sizes = _compose(context)
    started = time.time()

    async with llm_slot("main"):
        response = await main_llm.ainvoke(messages)
    record_llm_usage(response, "main")

    text = _clean_answer(content_to_text(response.content), context.question_text())
    print(
        f">>> #4 GEN: chunks={sizes['included']}/{sizes['chunks']} "
        f"context={sizes['context']} симв. history={sizes['history']} симв. "
        f"prompt={sizes['prompt']} симв. answer={len(text)} симв. "
        f"({time.time() - started:.2f}s)"
    )
    if not text:
        print(">>> #4 GEN EMPTY: модель вернула пустой ответ")

    return AssistantMessage(text=text or None, source="generate")


async def generate_web(
    context: Context,
    web_context: str,
    draft: str | None = None,
    on_chunk: Callable[[str], Awaitable[None]] | None = None,
) -> AssistantMessage:
    """#9: ответ по веб-источникам ПЛЮС чанкам и черновику #4.

    Чанки не выбрасываются: градер признал черновик неполным, но не ложным —
    значит, найденное верно, и веб лишь дополняет его.

    `context` — тот же замороженный снимок #3, что получал #4. `draft` —
    текст ответа #4. Проносится аргументом, а не через Context: журнал ещё
    не содержит ответа, ход закрывает терминальный узел. Пустой или
    отсутствующий черновик — норма (#4 вернул None): блока ЧЕРНОВИК не
    будет, останутся чанки и веб.

    `on_chunk` — если передан, модель читается потоком (`astream`) и
    очищенные куски сразу отдаются наружу (#10). Это финальная генерация
    без градера (#9 → END), поэтому её можно показывать по мере генерации.
    Без callback (eval, вопросы о покупке) — прежний buffered-путь.
    """
    if not web_context or not web_context.strip():
        raise ValueError(
            "#9 без веб-контекста: маршрутизация должна была закрыть ход "
            "как failed (route_after_web)"
        )

    messages, sizes = _compose(context, web_context.strip(), draft)
    question = context.question_text()
    started = time.time()

    if on_chunk is not None:
        return await _generate_web_stream(
            messages, sizes, question, started, on_chunk
        )

    async with llm_slot("main"):
        response = await main_llm.ainvoke(messages)
    record_llm_usage(response, "main")

    text = _clean_answer(content_to_text(response.content), question)

    # Страховка от копирования служебной строки: если после чистки не осталось
    # содержания, один раз просим ответить заново. Случай редкий, но у #9 нет
    # градера, и без повтора пользователь получил бы пустоту.
    if not text:
        print(">>> #9 GEN-WEB RETRY: модель вернула только служебную строку")
        retry = messages + [
            HumanMessage(
                content=(
                    "Предыдущий ответ пуст: в нём была только служебная фраза. "
                    "Ответь на ВОПРОС по ВЕБ-ИСТОЧНИКАМ и КОНТЕКСТУ. "
                    "Только содержание ответа, без заголовков и без пересказа вопроса."
                )
            )
        ]
        async with llm_slot("main"):
            response = await main_llm.ainvoke(retry)
        record_llm_usage(response, "main")
        text = _clean_answer(content_to_text(response.content), question)

    print(
        f">>> #9 GEN-WEB: chunks={sizes['included']}/{sizes['chunks']} "
        f"context={sizes['context']} симв. draft={sizes['draft']} симв. "
        f"web={sizes['web']} симв. history={sizes['history']} симв. "
        f"prompt={sizes['prompt']} симв. answer={len(text)} симв. "
        f"({time.time() - started:.2f}s)"
    )
    if not text:
        print(">>> #9 GEN-WEB EMPTY: модель вернула пустой ответ")

    return AssistantMessage(text=text or None, source="generate_web")


# ---------------------------------------------------------------------------
# Потоковая чистка финального ответа #9
# ---------------------------------------------------------------------------
# _clean_answer работает по целому тексту (regex по строкам и краям). Для
# потоковой выдачи нужен инкрементальный аналог: он держит только начало
# строки, пока нельзя исключить служебную обвязку, и хвостовые пробелы,
# а основной текст отдаёт сразу. Инвариант: склеенные куски равны
# итоговому тексту, который попадёт в журнал #3.
_SERVICE_PREFIXES = (
    "готовый ответ",
    "сразу готовый ответ",
    "без рассуждений",
    "не рассуждай",
    "не объясняй",
    "первое слово",
)


def _echo_prefix_possible(low: str) -> bool:
    """Может ли начало строки (lower) дорасти до «Ответ:» из _ECHO_RE."""
    if not low:
        return True
    target = "ответ"
    if len(low) <= len(target):
        return target.startswith(low)
    if not low.startswith(target):
        return False
    rest = low[len(target):]
    return all(ch in " \t" for ch in rest)


def _line_prefix_status(low: str) -> str:
    """wait — строка ещё может быть служебной; safe — обычный текст."""
    if low.startswith("="):
        return "wait"
    for phrase in _SERVICE_PREFIXES:
        if phrase.startswith(low) or low.startswith(phrase):
            return "wait"
    return "safe"


class _StreamCleaner:
    """Инкрементальная версия `_clean_answer` для потокового #9.

    Поддерживает: теги  think…</think>, ведущие маркеры «ОТВЕТ:» /
    «=== ОТВЕТ ===», служебные строки в начале строки, удаление хвостовых
    пробелов и строк-разделителей `=== … ===`. Вопрос-эхо и фразу «в
    источниках ответа нет» не вырезает: для потока это редкие случаи, а
    потоковый путь включается только для финального ответа по веб-источникам.
    """

    def __init__(self) -> None:
        self.buf = ""
        self.cr = ""
        self.think = False
        self.line_safe = False
        self.parts: list[str] = []
        self.pending_ws = ""

    @property
    def text(self) -> str:
        return "".join(self.parts)

    def _emit(self, text: str) -> str:
        if not text:
            return ""
        stripped = text.rstrip(" \t\n\r")
        tail = text[len(stripped):]
        out = ""
        if stripped:
            prefix = self.pending_ws if self.parts else ""
            out = prefix + stripped
            self.pending_ws = ""
            self.parts.append(out)
        self.pending_ws += tail
        return out

    def _drain(self, final: bool) -> list[str]:
        out: list[str] = []
        while self.buf:
            if self.think:
                match = _THINK_CLOSE_RE.search(self.buf)
                if match:
                    self.buf = self.buf[match.end():]
                    self.think = False
                    self.line_safe = False
                    continue
                if final:
                    self.buf = _THINK_OPEN_RE.sub("", self.buf)
                    self.think = False
                    self.line_safe = False
                    continue
                break

            if not self.line_safe:
                stripped = self.buf.lstrip(" \t\n\r")
                ws_prefix = self.buf[: len(self.buf) - len(stripped)]
                if not stripped:
                    self.buf = ""
                    if self.parts:
                        self.pending_ws += ws_prefix
                    break
                low = stripped.casefold()

                if stripped.startswith("<think") or (
                    stripped.startswith("<")
                    and len(low) < len("<think")
                    and "<think".startswith(low)
                ):
                    match = _THINK_OPEN_RE.match(stripped)
                    if match:
                        self.think = True
                        self.buf = stripped[match.end():]
                        continue
                    if not final:
                        break

                match = _ECHO_RE.match(stripped)
                if match:
                    rest = stripped[match.end():]
                    # Закрывающие «===» могут прийти по частям: не съедаем
                    # маркер, пока не известно, что '=' больше не добавится.
                    if (
                        not final
                        and not rest
                        and "\n" not in match.group()
                        and match.group().rstrip().endswith("=")
                    ):
                        break
                    self.buf = rest
                    continue

                if not final and _echo_prefix_possible(low):
                    break

                newline = stripped.find("\n")
                if newline != -1:
                    line = stripped[:newline]
                    rest = stripped[newline + 1:]
                    if _SERVICE_LINE_RE.match(line.strip()):
                        self.buf = rest
                        continue
                    self.buf = stripped
                    self.line_safe = True
                    if self.parts and ws_prefix:
                        self.pending_ws += ws_prefix
                    continue

                if final:
                    if _SERVICE_LINE_RE.match(stripped.strip()):
                        self.buf = ""
                        break
                    self.buf = stripped
                    self.line_safe = True
                    if self.parts and ws_prefix:
                        self.pending_ws += ws_prefix
                    continue

                if _line_prefix_status(low) != "safe":
                    break
                self.buf = stripped
                self.line_safe = True
                if self.parts and ws_prefix:
                    self.pending_ws += ws_prefix
                continue

            newline = self.buf.find("\n")
            if newline == -1:
                chunk = self.buf
                self.buf = ""
            else:
                chunk = self.buf[: newline + 1]
                self.buf = self.buf[newline + 1:]
                self.line_safe = False
            piece = self._emit(chunk)
            if piece:
                out.append(piece)
        return out

    def feed(self, delta: str) -> str:
        text = delta
        if self.cr:
            text = self.cr + text
            self.cr = ""
        if text.endswith("\r"):
            self.cr = "\r"
            text = text[:-1]
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        self.buf += text
        return "".join(self._drain(final=False))

    def finish(self) -> str:
        if self.cr:
            self.buf += "\n"
            self.cr = ""
        out = "".join(self._drain(final=True))
        self.pending_ws = ""
        return out


async def _generate_web_stream(
    messages: list[BaseMessage],
    sizes: dict[str, int],
    question: str,
    started: float,
    on_chunk: Callable[[str], Awaitable[None]],
) -> AssistantMessage:
    """Потоковая генерация #9 с очисткой кусков и тем же повтором при пустоте."""
    last_response = None

    async def run(prompt_messages: list[BaseMessage]) -> str:
        nonlocal last_response
        cleaner = _StreamCleaner()
        aggregate = None
        async with llm_slot("main"):
            async for chunk in main_llm.astream(prompt_messages):
                if aggregate is None:
                    aggregate = chunk
                else:
                    try:
                        aggregate = aggregate + chunk
                    except Exception:  # noqa: BLE001 — токены не должны рвать поток
                        aggregate = chunk
                text = content_to_text(getattr(chunk, "content", ""))
                if not text:
                    continue
                piece = cleaner.feed(text)
                if piece:
                    await on_chunk(piece)
        tail = cleaner.finish()
        if tail:
            await on_chunk(tail)
        last_response = aggregate
        if aggregate is not None:
            record_llm_usage(aggregate, "main")
        return cleaner.text

    text = await run(messages)
    streamed = bool(text.strip())
    if not text.strip():
        print(">>> #9 GEN-WEB RETRY: поток не дал видимого текста")
        retry = messages + [
            HumanMessage(
                content=(
                    "Предыдущий ответ пуст: в нём была только служебная фраза. "
                    "Ответь на ВОПРОС по ВЕБ-ИСТОЧНИКАМ и КОНТЕКСТУ. "
                    "Только содержание ответа, без заголовков и без пересказа вопроса."
                )
            )
        ]
        text = await run(retry)
        streamed = bool(text.strip())

    print(
        f">>> #9 GEN-WEB{' STREAM' if streamed else ''}: "
        f"chunks={sizes['included']}/{sizes['chunks']} "
        f"context={sizes['context']} симв. draft={sizes['draft']} симв. "
        f"web={sizes['web']} симв. history={sizes['history']} симв. "
        f"prompt={sizes['prompt']} симв. answer={len(text)} симв. "
        f"({time.time() - started:.2f}s)"
    )
    if not text:
        print(">>> #9 GEN-WEB EMPTY: модель вернула пустой ответ")
    return AssistantMessage(text=text or None, source="generate_web")
