# eval/report.py

"""
Сводка и markdown-отчёт по прогону.

Отчёт пишется в `eval/results/`:
    report-<run_id>.md
    summary-<run_id>.json

Один прогон — одна пара файлов, без истории и сравнения с прошлым.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .dataset import EvalCase
from .evaluators import Score, aggregate
from .judge import JudgeScores
from .pipeline import CaseResult, branch_of


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[index]


def _judge_summary(judges: dict[str, JudgeScores]) -> dict[str, Any]:
    values: dict[str, list[float]] = {
        "faithfulness": [],
        "relevance": [],
        "completeness": [],
    }
    errors = 0
    for scores in judges.values():
        if scores.error:
            errors += 1
            continue
        for name in values:
            value = getattr(scores, name)
            if value is not None:
                values[name].append(value)
    return {
        "n": len(judges) - errors,
        "errors": errors,
        **{name: _mean(items) for name, items in values.items()},
    }


def build_summary(
    *,
    run_id: str,
    dataset: str,
    cases: list[EvalCase],
    results: list[CaseResult],
    scores_by_case: dict[str, list[Score]],
    judges: dict[str, JudgeScores],
    generator_model: str,
    judge_model: str,
    started_at: str,
) -> dict[str, Any]:
    all_scores = [score for scores in scores_by_case.values() for score in scores]
    aggregates = aggregate(all_scores)
    latencies = [result.latency_s for result in results if not result.error]

    turns = [turn for result in results for turn in result.turns]
    input_tokens = sum(turn.input_tokens for turn in turns)
    output_tokens = sum(turn.output_tokens for turn in turns)
    total_tokens = sum(turn.total_tokens for turn in turns)
    llm_calls = sum(turn.llm_calls for turn in turns)
    token_summary = {
        "input": input_tokens,
        "output": output_tokens,
        "total": total_tokens,
        "calls": llm_calls,
        "mean_per_case": (total_tokens / len(results)) if results else None,
    }

    branches: dict[str, int] = {}
    verdicts: dict[str, int] = {}
    for result in results:
        if result.turns:
            last = result.turns[-1]
            branch = branch_of(last)
            branches[branch] = branches.get(branch, 0) + 1
            verdict = last.verdict or "—"
            verdicts[verdict] = verdicts.get(verdict, 0) + 1

    return {
        "run_id": run_id,
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": dataset,
        "generator_model": generator_model,
        "judge_model": judge_model,
        "cases": len(cases),
        "errors": sum(1 for result in results if result.error),
        "latency": {
            "mean_s": _mean(latencies),
            "p95_s": _p95(latencies),
        },
        "branches": branches,
        "verdicts": verdicts,
        "tokens": token_summary,
        "code": [asdict(item) for item in aggregates],
        "judge": _judge_summary(judges),
    }


def _render_markdown(
    summary: dict[str, Any],
    cases: list[EvalCase],
    results: list[CaseResult],
    scores_by_case: dict[str, list[Score]],
    judges: dict[str, JudgeScores],
) -> str:
    case_by_id = {case.id: case for case in cases}

    lines: list[str] = []
    lines.append(f"# Eval run `{summary['run_id']}`")
    lines.append("")
    lines.append(f"- dataset: `{summary['dataset']}`")
    lines.append(f"- generator: `{summary['generator_model']}`")
    lines.append(f"- judge: `{summary['judge_model']}`")
    lines.append(f"- cases: **{summary['cases']}**, errors: **{summary['errors']}**")
    latency = summary.get("latency") or {}
    lines.append(
        f"- latency: mean **{latency.get('mean_s') or 0:.1f}s**, "
        f"p95 **{latency.get('p95_s') or 0:.1f}s**"
    )
    tokens = summary.get("tokens") or {}
    mean_tokens = tokens.get("mean_per_case")
    lines.append(
        f"- tokens: input **{tokens.get('input', 0)}**, "
        f"output **{tokens.get('output', 0)}**, "
        f"total **{tokens.get('total', 0)}**"
        + (f" (~{mean_tokens:.0f}/case)" if mean_tokens is not None else "")
        + f", calls **{tokens.get('calls', 0)}**"
    )
    lines.append("")

    lines.append("## Code metrics")
    lines.append("")
    lines.append("| metric | n | mean | pass rate |")
    lines.append("|---|---:|---:|---:|")
    for item in summary.get("code") or []:
        name = item.get("name")
        pass_rate = item.get("pass_rate")
        lines.append(
            f"| `{name}` | {item.get('n')} | {item.get('mean'):.2f} | "
            f"{'—' if pass_rate is None else f'{pass_rate:.0%}'} |"
        )
    lines.append("")

    lines.append("## Judge metrics")
    lines.append("")
    judge = summary.get("judge") or {}
    lines.append("| metric | value |")
    lines.append("|---|---:|")
    for name in ("faithfulness", "relevance", "completeness"):
        value = judge.get(name)
        lines.append(
            f"| `{name}` | {'—' if value is None else f'{value:.2f}'} |"
        )
    lines.append(f"| `judge errors` | {judge.get('errors', 0)} |")
    lines.append("")

    lines.append("## Cases")
    lines.append("")
    lines.append("| case | branch | verdict | latency | tokens | code | judge f/r/c | error |")
    lines.append("|---|---|---|---:|---:|---|---|---|")
    for result in results:
        case = case_by_id.get(result.case_id)
        last = result.turns[-1] if result.turns else None
        branch = branch_of(last) if last else "—"
        verdict = (last.verdict if last else "") or "—"
        case_tokens = sum(turn.total_tokens for turn in result.turns)
        code_scores = scores_by_case.get(result.case_id, [])
        code_mean = _mean([score.value for score in code_scores])
        judge_scores = judges.get(result.case_id)
        judge_text = "—"
        if judge_scores is not None:
            if judge_scores.error:
                judge_text = "error"
            else:
                judge_text = "/".join(
                    "—" if getattr(judge_scores, name) is None else f"{getattr(judge_scores, name):.2f}"
                    for name in ("faithfulness", "relevance", "completeness")
                )
        error = (result.error or (last.error if last else ""))[:80]
        lines.append(
            f"| `{result.case_id}` | {branch} | {verdict} | "
            f"{result.latency_s:.1f}s | {case_tokens} | "
            f"{'—' if code_mean is None else f'{code_mean:.2f}'} | "
            f"{judge_text} | {error or '—'} |"
        )
    lines.append("")

    weak: list[tuple[str, str]] = []
    for result in results:
        code_scores = scores_by_case.get(result.case_id, [])
        failed = [score for score in code_scores if score.passed is False]
        judge_scores = judges.get(result.case_id)
        if failed:
            weak.append((result.case_id, "; ".join(f"{s.name}: {s.comment}" for s in failed[:3])))
        elif judge_scores is not None and not judge_scores.error and (judge_scores.faithfulness or 0) < 0.7:
            weak.append((result.case_id, f"faithfulness={judge_scores.faithfulness:.2f}"))
    if weak:
        lines.append("## Weak cases")
        lines.append("")
        for case_id, reason in weak[:20]:
            lines.append(f"- `{case_id}` — {reason}")
        lines.append("")

    return "\n".join(lines)


def write_report(
    *,
    out_dir: str | Path,
    summary: dict[str, Any],
    cases: list[EvalCase],
    results: list[CaseResult],
    scores_by_case: dict[str, list[Score]],
    judges: dict[str, JudgeScores],
) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    run_id = summary["run_id"]
    report_path = out / f"report-{run_id}.md"
    summary_path = out / f"summary-{run_id}.json"

    report_path.write_text(
        _render_markdown(summary, cases, results, scores_by_case, judges),
        encoding="utf-8",
    )
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report_path, summary_path


__all__ = ["build_summary", "write_report"]
