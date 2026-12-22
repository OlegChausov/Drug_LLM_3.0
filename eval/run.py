# eval/run.py

"""
CLI офлайн-eval прогона.

    python -m eval
    python -m eval --limit 5 --no-judge
    python -m eval --resume --run-id <id>
    python -m eval --validate-only

Стадии:
    1. generation — все кейсы через настоящий TURN_GRAPH;
    2. judge      — один проход LLM-судьёй (OpenAI-совместимый API);
    3. report     — код-метрики, сводка, markdown.

Generation и judge пишут JSONL. `--resume` продолжает с места остановки:
упавшие кейсы генерации перезапускаются, ошибки судьи пересчитываются.
Чтобы пересчитать судью целиком — удалите judge-*.jsonl.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .dataset import EvalCase, load_dataset
from .evaluators import score_case
from .judge import Judge, JudgeScores
from .pipeline import CaseResult, TurnTrace, run_case
from .report import build_summary, write_report

# .env — источник истины и для eval (локальный запуск на хосте). В контейнере
# файла нет, поэтому no-op: значения приходят из compose.
load_dotenv(override=True)


def _env(name: str, default: str = "") -> str:
    return str(os.getenv(name, default)).strip()


def _int_env(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _flag_env(name: str, default: bool = False) -> bool:
    raw = _env(name)
    if not raw:
        return default
    return raw.lower() in ("1", "true", "yes", "on")


# Модель флага LLM_NEMOTRON (см. LLM_app/llm.py) — только для отчёта eval.
NEMOTRON_DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl:free"


def _run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m eval",
        description="Офлайн-eval пайплайна Drug LLM.",
    )
    parser.add_argument(
        "--dataset",
        default=_env("EVAL_DATASET", "eval/golden.jsonl"),
        help="путь к golden.jsonl (по умолчанию EVAL_DATASET)",
    )
    parser.add_argument(
        "--out",
        default=_env("EVAL_RESULTS_DIR", "eval/results"),
        help="каталог для generations/judge/report",
    )
    parser.add_argument("--limit", type=int, default=0, help="первые N кейсов (0 — все)")
    parser.add_argument("--run-id", default="", help="id прогона (по умолчанию timestamp)")
    parser.add_argument("--resume", action="store_true", help="продолжить прерванный прогон")
    parser.add_argument("--no-judge", action="store_true", help="только код-метрики")
    parser.add_argument("--validate-only", action="store_true", help="проверить датасет и выйти")
    parser.add_argument(
        "--generator-model",
        default=_env("EVAL_GENERATOR_MODEL", ""),
        help="переопределить модель генерации (по умолчанию <PROVIDER>_MODEL или LLM_MODEL)",
    )

    parser.add_argument(
        "--judge-model",
        default=_env("EVAL_JUDGE_MODEL", ""),
        help="модель-судья (по умолчанию EVAL_JUDGE_MODEL; пусто — стадия judge пропускается)",
    )
    parser.add_argument(
        "--judge-api-url",
        default=_env("EVAL_JUDGE_API_URL", ""),
        help="URL chat/completions судьи (пусто — <PROVIDER>_BASE_URL)",
    )
    parser.add_argument(
        "--judge-api-key",
        default=_env("EVAL_JUDGE_API_KEY", ""),
        help="ключ API-судьи (пусто — <PROVIDER>_API_KEY, если endpoint свой)",
    )
    parser.add_argument(
        "--judge-context-max-chars",
        type=int,
        default=_int_env("EVAL_JUDGE_CONTEXT_MAX_CHARS", 5000),
        help="сколько символов RAG-источников давать судье",
    )
    parser.add_argument(
        "--judge-web-context-max-chars",
        type=int,
        default=_int_env("EVAL_JUDGE_WEB_CONTEXT_MAX_CHARS", 0),
        help="сколько символов веб-источников давать судье (0 — как у RAG)",
    )
    parser.add_argument(
        "--judge-timeout",
        type=float,
        default=_float_env("EVAL_JUDGE_TIMEOUT", 1800.0),
        help="таймаут одного вызова судьи, секунды",
    )
    parser.add_argument(
        "--judge-max-retries",
        type=int,
        default=_int_env("EVAL_JUDGE_MAX_RETRIES", 5),
        help="повторов API-судьи при 429/5xx",
    )
    parser.add_argument(
        "--judge-max-tokens",
        type=int,
        default=_int_env("EVAL_JUDGE_MAX_TOKENS", 2048),
        help="лимит токенов ответа судьи (reasoning тоже тратит его)",
    )
    parser.add_argument(
        "--judge-min-interval",
        type=float,
        default=_float_env("EVAL_JUDGE_MIN_INTERVAL", 21.0),
        help="минимальная пауза между вызовами судьи, секунды (free Google ~3/мин)",
    )
    parser.add_argument(
        "--judge-retry-backoff",
        type=float,
        default=_float_env("EVAL_JUDGE_RETRY_BACKOFF", 30.0),
        help="базовая пауза перед повтором, секунды",
    )
    return parser.parse_args(argv)


def _api_prefix() -> str:
    """Префикс env-переменных активного API-провайдера."""
    # Флаг Nemotron (по умолчанию True) перекрывает LLM_PROVIDER так же,
    # как в LLM_app/llm.py.
    if _flag_env("LLM_NEMOTRON", True):
        return "OPENROUTER"
    provider = _env("LLM_PROVIDER", "custom").strip().lower()
    if provider == "groq":
        return "GROQ"
    if provider in ("custom", "api", "openai"):
        return "LLM_API"
    return "OPENROUTER"


def _api_env_name(name: str) -> str:
    """Имя переменной провайдера: GROQ_*, OPENROUTER_* или LLM_/LLM_API_*."""
    prefix = _api_prefix()
    if prefix == "LLM_API":
        return {
            "BASE_URL": "LLM_API_BASE_URL",
            "API_KEY": "LLM_API_KEY",
            "MODEL": "LLM_MODEL",
            "MODEL_EXTRACT": "LLM_MODEL_EXTRACT",
            "MODEL_GRADER": "LLM_MODEL_GRADER",
        }.get(name, f"LLM_API_{name}")
    return f"{prefix}_{name}"


def _set_generator_model(model: str) -> None:
    """Подменить модель генерации до импорта LLM_app.llm (он читает env)."""
    if not model:
        return
    # Имена переменных считаем до возможного отключения флага: при
    # LLM_NEMOTRON=True активны OPENROUTER_*.
    names = [_api_env_name(name) for name in ("MODEL", "MODEL_EXTRACT", "MODEL_GRADER")]
    if _flag_env("LLM_NEMOTRON", True):
        # Явная модель важнее бесплатной Nemotron, но провайдер оставляем
        # OpenRouter: иначе ключ и base URL не совпадут с OPENROUTER_MODEL.
        os.environ["LLM_NEMOTRON"] = "False"
        os.environ["LLM_PROVIDER"] = "openrouter"
        print(">>> EVAL: явная модель генератора перекрывает LLM_NEMOTRON")
    for name in names:
        os.environ[name] = model
    print(f">>> EVAL: генератор = {model}")


def _result_to_dict(result: CaseResult) -> dict[str, Any]:
    return asdict(result)


def _result_from_dict(data: dict[str, Any]) -> CaseResult:
    turns = [
        TurnTrace(
            question=str(item.get("question") or ""),
            outcome=str(item.get("outcome") or "failed"),
            verdict=str(item.get("verdict") or ""),
            reason=str(item.get("reason") or ""),
            search_query=str(item.get("search_query") or ""),
            answer=str(item.get("answer") or ""),
            chunks=list(item.get("chunks") or []),
            web_context=str(item.get("web_context") or ""),
            web_attempted=bool(item.get("web_attempted")),
            input_tokens=int(item.get("input_tokens") or 0),
            output_tokens=int(item.get("output_tokens") or 0),
            total_tokens=int(item.get("total_tokens") or 0),
            llm_calls=int(item.get("llm_calls") or 0),
            latency_s=float(item.get("latency_s") or 0.0),
            error=str(item.get("error") or ""),
        )
        for item in (data.get("turns") or [])
    ]
    return CaseResult(
        case_id=str(data.get("case_id") or ""),
        turns=turns,
        latency_s=float(data.get("latency_s") or 0.0),
        error=str(data.get("error") or ""),
    )


def _load_results(path: Path) -> list[CaseResult]:
    results: list[CaseResult] = []
    if not path.is_file():
        return results
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            results.append(_result_from_dict(json.loads(line)))
        except Exception as exc:  # noqa: BLE001 — битая строка не должна ломать resume
            print(f">>> EVAL: пропускаю битую строку {path.name}: {exc}")
    return results


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()


def _load_judges(path: Path) -> dict[str, JudgeScores]:
    judges: dict[str, JudgeScores] = {}
    if not path.is_file():
        return judges
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
            case_id = str(data.pop("case_id"))
            judges[case_id] = JudgeScores(**data)
        except Exception as exc:  # noqa: BLE001
            print(f">>> EVAL: пропускаю битую строку {path.name}: {exc}")
    return judges


def _context_from_trace(trace: TurnTrace) -> str:
    parts: list[str] = []
    for index, chunk in enumerate(trace.chunks, 1):
        document = chunk.get("document") or ""
        section = chunk.get("section") or ""
        text = chunk.get("text") or ""
        header = " | ".join(item for item in (document, section) if item) or f"чанк {index}"
        parts.append(f"[{index}] {header}\n{text}")
    return "\n\n".join(parts)


async def _run_generation(
    args: argparse.Namespace,
    cases: list[EvalCase],
    out: Path,
    run_id: str,
) -> list[CaseResult]:
    path = out / f"generations-{run_id}.jsonl"
    loaded = _load_results(path) if args.resume else []
    results = loaded
    # Упавший кейс не считается готовым: после --resume его нужно прогнать
    # заново (частый случай — дневной лимит 429). Успешные не трогаем.
    if args.resume:
        results = [result for result in loaded if not result.error]
    done = {result.case_id for result in results}
    if args.resume and done:
        print(f">>> EVAL: resume generation, уже готово {len(done)}")
    if len(results) < len(loaded):
        print(">>> EVAL: упавшие кейсы будут перегенерированы")

    total = len(cases)
    for index, case in enumerate(cases, 1):
        if case.id in done:
            continue
        print(f">>> EVAL [{index}/{total}] generation {case.id} ...", flush=True)
        started = time.perf_counter()
        result = await run_case(case)
        _append_jsonl(path, _result_to_dict(result))
        results.append(result)
        print(
            f">>> EVAL [{index}/{total}] {case.id}: "
            f"{result.latency_s:.1f}s error={result.error or '—'}",
            flush=True,
        )
    return results


async def _run_judge(
    args: argparse.Namespace,
    cases: list[EvalCase],
    results: list[CaseResult],
    out: Path,
    run_id: str,
) -> dict[str, JudgeScores]:
    if args.no_judge:
        return {}
    if not args.judge_model:
        print(
            ">>> EVAL: не задана модель судьи (EVAL_JUDGE_MODEL или --judge-model) — "
            "стадия judge пропущена",
            flush=True,
        )
        return {}

    path = out / f"judge-{run_id}.jsonl"
    judges = _load_judges(path) if args.resume else {}
    # Кейс с ошибкой судьи не считается оценённым: после --resume его нужно
    # оценить заново.
    done = {case_id for case_id, scores in judges.items() if not scores.error}
    if all(result.case_id in done for result in results):
        return judges

    api_url = args.judge_api_url
    prefix = _api_prefix()
    base_default = {
        "GROQ": "https://api.groq.com/openai/v1",
        "LLM_API": "",
    }.get(prefix, "https://openrouter.ai/api/v1")
    base = _env(_api_env_name("BASE_URL"), base_default).rstrip("/")
    if not api_url:
        api_url = (base + "/chat/completions") if base else ""
    # Ключ — fallback только для собственного endpoint. Иначе Google/другой
    # провайдер получил бы чужой ключ и вернул невнятный 401.
    # OpenRouter-судья используется и при генераторе на custom/Groq, поэтому
    # openrouter.ai проверяется отдельно, а не через base генератора.
    api_key = args.judge_api_key
    if not api_key and "openrouter.ai" in api_url:
        api_key = _env("OPENROUTER_API_KEY", "") or _env("openrouter_api_key", "")
    if not api_key:
        base_host = base.split("//")[-1].split("/")[0]
        if base_host and base_host in api_url:
            api_key = _env(_api_env_name("API_KEY"), "")

    judge = Judge(
        model=args.judge_model,
        api_url=api_url,
        api_key=api_key,
        num_predict=args.judge_max_tokens,
        context_max_chars=args.judge_context_max_chars,
        web_context_max_chars=args.judge_web_context_max_chars,
        timeout=args.judge_timeout,
        json_mode=_env("EVAL_JUDGE_JSON_MODE", "1").lower()
        in ("1", "true", "yes", "on"),
        max_retries=args.judge_max_retries,
        retry_backoff_s=args.judge_retry_backoff,
    )
    case_by_id = {case.id: case for case in cases}
    total = len(results)
    interval = max(0.0, args.judge_min_interval)
    last_call_at = 0.0

    print(">>> EVAL: проверяю доступность судьи ...", flush=True)
    error = await judge.ping()
    if error:
        print(
            f">>> EVAL: судья недоступен, стадия judge пропущена: {error}",
            flush=True,
        )
        return judges

    for index, result in enumerate(results, 1):
        if result.case_id in done:
            continue
        case = case_by_id.get(result.case_id)
        if case is None or not result.turns:
            continue
        last = result.turns[-1]
        if result.error or not (last.answer or "").strip():
            judges[result.case_id] = JudgeScores(error="нет ответа для оценки")
            _append_jsonl(
                path,
                {"case_id": result.case_id, **judges[result.case_id].as_dict()},
            )
            continue

        print(f">>> EVAL [{index}/{total}] judge {result.case_id} ...", flush=True)
        if last_call_at and interval:
            wait = interval - (time.monotonic() - last_call_at)
            if wait > 0:
                print(f">>> JUDGE: пауза {wait:.0f} с (free ~3/мин)", flush=True)
                await asyncio.sleep(wait)
        scores = await judge.score(
            question=last.question,
            context=_context_from_trace(last),
            answer=last.answer,
            web_context=last.web_context,
        )
        last_call_at = time.monotonic()
        judges[result.case_id] = scores
        _append_jsonl(path, {"case_id": result.case_id, **scores.as_dict()})
        print(
            f">>> EVAL [{index}/{total}] {result.case_id}: "
            f"f={scores.faithfulness} r={scores.relevance} "
            f"c={scores.completeness} error={scores.error or '—'}",
            flush=True,
        )
    return judges


async def _main(args: argparse.Namespace) -> int:
    from LLM_app.observability import init_tracing

    run_id = args.run_id or _run_id()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cases = load_dataset(args.dataset)
    if args.limit > 0:
        cases = cases[: args.limit]
    print(f">>> EVAL: dataset={args.dataset} cases={len(cases)} run_id={run_id}")

    if args.validate_only:
        for case in cases:
            print(
                f"  - {case.id}: turns={len(case.turns)} "
                f"branches={case.expected_branches} "
                f"verdicts={case.expected_verdicts}"
            )
        return 0

    _set_generator_model(args.generator_model)
    # init_tracing до первого LLM-вызова: auto_instrument должен успеть
    # подписаться на LangChain/LangGraph.
    init_tracing(project_name=_env("EVAL_PHOENIX_PROJECT", "drug-llm-eval"))

    generator_model = args.generator_model or _env(_api_env_name("MODEL"), "")
    if not generator_model and _flag_env("LLM_NEMOTRON", True):
        generator_model = _env("LLM_NEMOTRON_MODEL") or NEMOTRON_DEFAULT_MODEL

    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    results = await _run_generation(args, cases, out, run_id)
    judges = await _run_judge(args, cases, results, out, run_id)

    case_by_id = {case.id: case for case in cases}
    scores_by_case = {
        result.case_id: score_case(case_by_id[result.case_id], result)
        for result in results
        if result.case_id in case_by_id
    }

    summary = build_summary(
        run_id=run_id,
        dataset=args.dataset,
        cases=cases,
        results=results,
        scores_by_case=scores_by_case,
        judges=judges,
        generator_model=generator_model,
        judge_model="—" if args.no_judge or not args.judge_model else args.judge_model,
        started_at=started_at,
    )
    report_path, summary_path = write_report(
        out_dir=out,
        summary=summary,
        cases=cases,
        results=results,
        scores_by_case=scores_by_case,
        judges=judges,
    )

    print(f">>> EVAL: report={report_path}")
    print(f">>> EVAL: summary={summary_path}")
    print(
        f">>> EVAL: cases={summary['cases']} errors={summary['errors']} "
        f"latency_mean={summary['latency']['mean_s']} "
        f"judge={summary['judge']}"
    )
    for item in summary.get("code") or []:
        print(f"    {item['name']}: mean={item['mean']:.2f} n={item['n']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        return asyncio.run(_main(args))
    except KeyboardInterrupt:
        print(">>> EVAL: прервано пользователем")
        return 130
    finally:
        # BatchSpanProcessor теряет последнюю пачку, если процесс выходит
        # без flush — в коротком eval-прогоне это почти все спаны.
        from LLM_app.observability import shutdown_tracing

        shutdown_tracing()


if __name__ == "__main__":
    sys.exit(main())
