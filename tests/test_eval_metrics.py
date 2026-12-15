# tests/test_eval_metrics.py

"""
Тесты детерминированного слоя eval: без сети, без LLM и без моделей.

Запуск (у pytest тоже подхватится):

    python -m unittest discover -s tests -v

Зачем это нужно: код-метрики (branch/verdict/answer/missing/citation) и разбор
ответа судьи — единственная часть eval, которую можно проверить офлайн. Если
они сломаются, отчёт врёт, а внешне всё выглядит рабочим.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from eval.dataset import load_dataset
from eval.evaluators import aggregate, score_case
from eval.judge import _bool_or_none, _float_or_none, _json_object, _regex_scores
from eval.pipeline import CaseResult, TurnTrace


def _write_jsonl(lines: list[dict]) -> Path:
    path = Path(tempfile.mkdtemp()) / "golden.jsonl"
    path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in lines),
        encoding="utf-8",
    )
    return path


def _scores_by_name(scores) -> dict[str, float]:
    return {score.name: score.value for score in scores}


class DatasetTest(unittest.TestCase):
    def test_scalar_branch_applies_to_last_turn(self) -> None:
        cases = load_dataset(
            _write_jsonl(
                [{"id": "multi", "turns": ["q1", "q2"], "expected_branch": "ok"}]
            )
        )
        self.assertEqual(cases[0].expected_branches, [None, "ok"])

    def test_alternatives_and_per_turn_lists(self) -> None:
        cases = load_dataset(
            _write_jsonl(
                [
                    {
                        "id": "alt",
                        "turns": ["q1", "q2"],
                        "expected_branches": ["ok", "web|failed"],
                        "expected_verdicts": ["ok", "incomplete|hallucination"],
                    }
                ]
            )
        )
        self.assertEqual(cases[0].expected_branches, ["ok", "web|failed"])
        self.assertEqual(cases[0].expected_verdicts, ["ok", "incomplete|hallucination"])

    def test_comments_and_blank_lines_are_skipped(self) -> None:
        path = _write_jsonl([{"id": "one", "question": "q", "expected_branch": "ok"}])
        path.write_text(
            "# комментарий\n\n" + path.read_text(encoding="utf-8") + "\n\n",
            encoding="utf-8",
        )
        self.assertEqual(len(load_dataset(path)), 1)

    def test_unknown_branch_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            load_dataset(
                _write_jsonl([{"id": "bad", "question": "q", "expected_branch": "maybe"}])
            )

    def test_duplicate_ids_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            load_dataset(
                _write_jsonl(
                    [
                        {"id": "dup", "question": "q", "expected_branch": "ok"},
                        {"id": "dup", "question": "q2", "expected_branch": "ok"},
                    ]
                )
            )


class CodeMetricsTest(unittest.TestCase):
    def _case(self, **kwargs) -> object:
        from eval.dataset import EvalCase

        return EvalCase(id="c", turns=["q"], **kwargs)

    def test_matching_branch_and_answer_pass(self) -> None:
        case = self._case(expected_branches=["ok"], expected_verdicts=["ok"])
        result = CaseResult(
            case_id="c",
            turns=[TurnTrace(question="q", outcome="answered", verdict="ok", answer="ответ")],
        )
        scores = _scores_by_name(score_case(case, result))
        self.assertEqual(scores["branch.t1"], 1.0)
        self.assertEqual(scores["verdict.t1"], 1.0)
        self.assertEqual(scores["answer.nonempty.t1"], 1.0)

    def test_wrong_branch_fails(self) -> None:
        case = self._case(expected_branches=["ok"])
        # Ветка считается по web_attempted, а не по outcome (см. branch_of).
        result = CaseResult(
            case_id="c",
            turns=[TurnTrace(question="q", outcome="answered", web_attempted=True, answer="ответ")],
        )
        self.assertEqual(_scores_by_name(score_case(case, result))["branch.t1"], 0.0)

    def test_empty_answer_on_answered_branch_fails(self) -> None:
        case = self._case(expected_branches=["ok"])
        result = CaseResult(
            case_id="c", turns=[TurnTrace(question="q", outcome="answered", answer="   ")]
        )
        self.assertEqual(_scores_by_name(score_case(case, result))["answer.nonempty.t1"], 0.0)

    def test_failed_branch_has_no_answer_metric(self) -> None:
        """У failed ответа нет по дизайну, поэтому метрика не должна штрафовать."""
        case = self._case(expected_branches=["failed"])
        result = CaseResult(
            case_id="c", turns=[TurnTrace(question="q", outcome="failed", answer="")]
        )
        scores = _scores_by_name(score_case(case, result))
        self.assertNotIn("answer.nonempty.t1", scores)
        self.assertEqual(scores["branch.t1"], 1.0)

    def test_citation_requires_url_from_context(self) -> None:
        case = self._case(expected_branches=["web"])
        cited = TurnTrace(
            question="q",
            outcome="answered",
            web_attempted=True,
            answer="см. https://example.org/a",
            web_context="URL: https://example.org/a\nтекст",
        )
        self.assertEqual(
            _scores_by_name(score_case(case, CaseResult(case_id="c", turns=[cited])))[
                "web.citation"
            ],
            1.0,
        )

        uncited = TurnTrace(
            question="q",
            outcome="answered",
            web_attempted=True,
            answer="без ссылок",
            web_context="URL: https://example.org/a\nтекст",
        )
        self.assertEqual(
            _scores_by_name(score_case(case, CaseResult(case_id="c", turns=[uncited])))[
                "web.citation"
            ],
            0.0,
        )

    def test_missing_terms_partial_credit(self) -> None:
        case = self._case(expected_branches=["web"], expected_missing_terms=["цена", "дозировка"])
        result = CaseResult(
            case_id="c",
            turns=[
                TurnTrace(
                    question="q",
                    outcome="web",
                    answer="ответ",
                    search_query="цена сертралина",
                )
            ],
        )
        self.assertEqual(_scores_by_name(score_case(case, result))["missing.terms"], 0.5)

    def test_case_error_is_penalized(self) -> None:
        case = self._case(expected_branches=["ok"])
        result = CaseResult(case_id="c", turns=[], error="429 rate limit")
        self.assertEqual(_scores_by_name(score_case(case, result))["case.error"], 0.0)

    def test_aggregate_groups_by_family(self) -> None:
        case = self._case(expected_branches=["ok", "ok"])
        result = CaseResult(
            case_id="c",
            turns=[
                TurnTrace(question="q1", outcome="answered", verdict="ok", answer="a"),
                TurnTrace(question="q2", outcome="answered", verdict="ok", answer="b"),
            ],
        )
        aggregates = {item.name: item for item in aggregate(score_case(case, result))}
        self.assertEqual(aggregates["branch"].n, 2)
        self.assertEqual(aggregates["branch"].mean, 1.0)
        self.assertEqual(aggregates["branch"].pass_rate, 1.0)


class JudgeParsingTest(unittest.TestCase):
    def test_json_with_prose_around_is_parsed(self) -> None:
        text = 'Вот оценки:\n{"faithfulness": 1.0, "grounded": true}\nГотово.'
        self.assertEqual(_json_object(text)["faithfulness"], 1.0)

    def test_truncated_json_returns_empty_dict(self) -> None:
        self.assertEqual(_json_object('{"faithfulness": 1.0, "relevance"'), {})

    def test_regex_fallback_reads_truncated_scales(self) -> None:
        text = '{"faithfulness": 0.8, "relevance": 0.5, "completeness": 1.0, "groun'
        scores = _regex_scores(text)
        self.assertEqual(scores["faithfulness"], "0.8")
        self.assertEqual(scores["relevance"], "0.5")

    def test_float_is_clamped_to_unit_range(self) -> None:
        self.assertEqual(_float_or_none(1.5), 1.0)
        self.assertEqual(_float_or_none(-0.2), 0.0)
        self.assertIsNone(_float_or_none("нет оценки"))

    def test_russian_booleans(self) -> None:
        self.assertIs(_bool_or_none("да"), True)
        self.assertIs(_bool_or_none("Нет"), False)
        self.assertIsNone(_bool_or_none("может быть"))


if __name__ == "__main__":
    unittest.main()
