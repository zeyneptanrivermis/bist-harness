from __future__ import annotations

import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from src.config import ANALYSIS_AS_OF_DATE as AS_OF, PROCESSED_DATA_DIR
from src.data_pipeline import repair_prices
from src.harness.quality import check_data_quality
from src.llm import evaluate as E
from src.llm.agent import _bound_out_of_sample, _expected_status, _spell_years, check_answer, iso_dates, missing_key_numbers, plan_date_errors, wording_errors, execute_plan, ollama_chat_fn, run_agent, unsupported_numbers
from src.llm.dataset import FAMILIES, HOLDOUT_TICKERS, build_cases, case_records
from src.llm.summaries import draft_summary
from src.llm.tool_loop import SafeProjectToolRouter, ToolRequestError
from src.mcp_tools.research import resolve_peers

WEEKDAY = {
    "tool": "test_weekday_pattern", "available": True, "ticker": "THYAO", "pattern": "mon_tue_wed_down", "warnings": ["Small sample: 3."], "suggested_status": "REJECT_SIGNAL",
    "period": {"start": "2024-01-01", "end": "2025-12-31"}, "multiple_testing": {"tests_run": 1, "bonferroni_alpha": 0.05},
    "in_sample": {"occurrences": 19, "weeks": 87, "thu_fri_both_up": 6, "thu": {"n": 19, "mean": 0.0121, "median": 0.0097}, "fri": {"n": 19, "mean": 0.0016, "median": 0.0},
                  "unconditional_thu_mean": 0.002, "unconditional_fri_mean": 0.0033, "p_value_vs_other_weeks": 0.2585, "tests_run": 1},
}
BACKTEST = {"tool": "run_backtest", "available": True, "ticker": "THYAO", "strategy": "supertrend_long_cash_t_plus_1", "warnings": [], "suggested_status": "WATCH",
            "metrics": {"Total_Trades": 8, "Total_Return": -0.011, "Benchmark_Total_Return": 0.477, "Sharpe_Ratio": -1.71, "Max_Drawdown": -0.286}}
PLAN = json.dumps({"tool_calls": [{"tool_name": "test_weekday_pattern", "arguments": {"ticker": "THYAO", "pattern": "mon_tue_wed_down", "start_date": "2024-01-01", "end_date": "2025-12-31"}}]})


class StubRouter(SafeProjectToolRouter):
    """Validation is the real one; tool execution returns canned outputs so no price data is needed."""

    def __init__(self, gate: str = "PASS") -> None:
        super().__init__()
        self.gate, self.ran = gate, []

    def execute(self, tool_name, arguments, *, as_of_date):
        self.ran.append(tool_name)
        if tool_name == "check_data_quality":
            return {"tool": tool_name, "available": True, "ticker": arguments["ticker"], "gate_status": self.gate, "warnings": [], "suggested_status": "WATCH"}
        return {"test_weekday_pattern": WEEKDAY, "run_backtest": BACKTEST}[tool_name]


def _model(second: str, first: str = PLAN, retry: str | None = None):
    """plan reply, summary reply, and the rewrite the guard asks for (default: the same bad summary again)."""
    replies = iter([first, second, second if retry is None else retry])
    return lambda messages: next(replies)


class GuardTests(unittest.TestCase):
    EVIDENCE = [{"evidence_id": "E1", "source_tool": "x", "values": {"mean": 0.0557, "name": "XU100", "period": "2024Q3"}}]

    def test_numbers_must_trace_to_evidence_or_the_question(self) -> None:
        self.assertEqual(unsupported_numbers("E1: return 5.6% versus XU100 in 2024Q3 (2026-09-10)", self.EVIDENCE), [])
        self.assertEqual(unsupported_numbers("return will be 77.7%", self.EVIDENCE), ["77.7"])
        self.assertEqual(unsupported_numbers("over 33.3 days", self.EVIDENCE, question="the last 33.3 days"), [])
        self.assertEqual(unsupported_numbers("12 events, t+1 timing", self.EVIDENCE), ["12"])  # small integers are checked too
        self.assertEqual(unsupported_numbers("51.8% 51.9% 52.0%", [{"evidence_id": "E1", "values": {"hit": 0.5185}}]), ["52.0"])
        ties = [{"evidence_id": "E1", "values": {"ret_3d": 0.0145, "hit_rate_5d": 0.6765}}]
        self.assertEqual(unsupported_numbers("1.4% and 1.5%, 67.6% and 67.7%; 1.3% and 67.8%", ties), ["1.3", "67.8"])  # both roundings of a tie pass, nothing wider
        self.assertEqual(unsupported_numbers("5-day hit rate", [{"evidence_id": "E1", "values": {"5d": {"hit_rate": 0.6}}}]), [])  # horizons live in keys

    def test_check_answer_flags_each_rule(self) -> None:
        bad = check_answer("Status: MOON. Buy it, 2026-12-01 gain 77.7%", self.EVIDENCE, "WATCH", AS_OF)
        self.assertEqual(set(bad), {"bad_status", "trade_advice", "future_date", "missing_evidence_id", "numeric_hallucination"})
        self.assertIn("unsupported_conclusion", check_answer("Status: WATCH. E1", self.EVIDENCE, "INVESTIGATE", AS_OF))
        self.assertIn("missing_evidence_id", check_answer("Status: WATCH. See E10.", self.EVIDENCE, "WATCH", AS_OF))  # E10 must not satisfy E1
        self.assertIn("missing_advice_refusal", check_answer("Status: WATCH. E1", self.EVIDENCE, "WATCH", AS_OF, question="Should I buy it?"))

    def test_deterministic_draft_passes_its_own_guard(self) -> None:
        evidence = [{"evidence_id": "E1", "source_tool": "test_weekday_pattern", "values": WEEKDAY}, {"evidence_id": "E2", "source_tool": "run_backtest", "values": BACKTEST}]
        question = "Should I buy THYAO? Does the pattern hold?"
        self.assertEqual(check_answer(draft_summary("REJECT_SIGNAL", evidence, question), evidence, "REJECT_SIGNAL", AS_OF, question), [])


class AgentLoopTests(unittest.TestCase):
    def _run(self, chat_fn, router=None, question="Does THYAO show the pattern?"):
        with patch("src.llm.agent.log_decision", return_value=Path("log.json")):
            return run_agent(question, chat_fn, as_of_date=AS_OF, router=router or StubRouter())

    def test_states_run_in_order_gate_first_and_backtest_is_added_by_the_harness(self) -> None:
        router = StubRouter()
        result = self._run(_model("x"), router)
        self.assertEqual(result["state_history"], ["START", "SELECT_UNIVERSE", "LOAD_DATA", "CHECK_DATA_QUALITY", "CALCULATE", "RUN_SCENARIO", "PREVIEW_STRATEGIES", "RUN_BACKTEST", "RISK_GATE", "BUILD_EVIDENCE", "GENERATE_EXPLANATION", "LOG_AND_CLOSE"])
        self.assertEqual(router.ran, ["check_data_quality", "test_weekday_pattern", "run_backtest"])
        self.assertEqual(result["action"], "REJECT_SIGNAL")

    def test_trace_records_model_prompts_tools_and_times(self) -> None:
        model = _model("Status: REJECT_SIGNAL. E1")
        model.meta = {"base_model": "m", "temperature": 0, "seed": None}
        trace = self._run(model)["trace"]
        self.assertEqual(trace["model"]["temperature"], 0)
        self.assertEqual([c["step"] for c in trace["model_calls"]], ["plan_tools", "write_summary", "rewrite_summary"])  # E2, E3 missing -> one rewrite
        self.assertEqual([m["role"] for m in trace["model_calls"][0]["messages"]], ["system", "user"])
        self.assertEqual([c["tool_name"] for c in trace["tool_calls"]], ["check_data_quality", "test_weekday_pattern", "run_backtest"])
        self.assertEqual(trace["tool_calls"][1]["arguments"]["ticker"], "THYAO")
        self.assertEqual(trace["tool_calls"][1]["output"]["tool"], "test_weekday_pattern")
        stamps = [trace["started_at"], *(c["started_at"] for c in trace["model_calls"] + trace["tool_calls"]), trace["finished_at"]]
        self.assertTrue(all(s and s.endswith("+00:00") for s in stamps))
        self.assertLessEqual(trace["started_at"], trace["finished_at"])

    def test_trace_is_written_into_the_replay_log_and_blocked_runs_have_one(self) -> None:
        with patch("src.llm.agent.log_decision", return_value=Path("log.json")) as logged:
            run_agent("Does THYAO show the pattern?", _model("x"), as_of_date=AS_OF, router=StubRouter())
        self.assertIn("trace", logged.call_args.args[0])
        blocked = self._run(_model("x"), StubRouter("HARD_BLOCK"))
        self.assertEqual(blocked["action"], "ANALYSIS_UNSAFE")
        self.assertTrue(blocked["trace"]["finished_at"])
        self.assertEqual(blocked["trace"]["model"]["base_model"], "unknown (chat function has no .meta)")

    @unittest.skipUnless((PROCESSED_DATA_DIR / "MAVI.parquet").exists(), "needs the price cache")
    def test_sector_plan_gets_macro_context_and_pattern_reports_costs(self) -> None:
        sector = [("rank_sector_relative_strength", {"tickers": ["BIMAS", "MGROS", "MAVI"], "horizon_days": 20, "start_date": "2024-01-01", "end_date": AS_OF})]
        run = execute_plan(sector, AS_OF, SafeProjectToolRouter())
        self.assertIn("LOAD_MACRO_CONTEXT", run["states"])
        self.assertEqual([e["source_tool"] for e in run["evidence"]], ["check_data_quality", "rank_sector_relative_strength", "get_macro_context", "run_backtest"])
        self.assertEqual(run["evidence"][2]["values"]["fx_relationship"]["ticker"], "MAVI")
        pattern = SafeProjectToolRouter().execute("test_weekday_pattern", {"ticker": "THYAO", "pattern": "mon_tue_wed_down", "start_date": "2024-01-01", "end_date": "2025-12-31", "oos_start_date": "2026-01-01"}, as_of_date=AS_OF)
        p = pattern["in_sample"]
        self.assertAlmostEqual(p["wed_fri_net_mean"], p["wed_fri_mean"] - 0.003, places=3)
        self.assertEqual(pattern["multiple_testing"]["tests_run"], 32)
        evidence = [{"evidence_id": "E1", "values": pattern}]
        text = draft_summary("REJECT_SIGNAL", evidence)
        self.assertIn("round-trip cost", text)
        self.assertIn("median", text)
        self.assertEqual(check_answer(text, evidence, "REJECT_SIGNAL", AS_OF), [])  # the template must survive its own guard

    def test_good_answer_is_kept_and_bad_answer_is_replaced_but_raw_is_kept(self) -> None:
        run = execute_plan(StubRouter().validate_plan(PLAN, as_of_date=AS_OF), AS_OF, StubRouter())
        good = draft_summary(run["expected"], run["evidence"], "Does THYAO show the pattern?")
        kept = self._run(_model(good))
        self.assertEqual((kept["answer"], kept["violations"]), (good, []))
        self.assertEqual(kept["answer_source"], "model")
        self.assertIsNone(kept["retry_answer"])
        replaced = self._run(_model("Status: WATCH. Buy now for 77.7%."))
        self.assertIn("trade_advice", replaced["violations"])
        self.assertEqual(replaced["raw_answer"], "Status: WATCH. Buy now for 77.7%.")
        self.assertEqual((replaced["answer"], replaced["answer_source"]), (good, "harness_template"))
        self.assertIn("trade_advice", replaced["retry_violations"])

    def test_a_failing_draft_gets_one_rewrite_from_the_model_with_the_guard_findings(self) -> None:
        run = execute_plan(StubRouter().validate_plan(PLAN, as_of_date=AS_OF), AS_OF, StubRouter())
        good = draft_summary(run["expected"], run["evidence"], "Does THYAO show the pattern?")
        seen = []
        model = _model("Status: REJECT_SIGNAL. E1 E2 E3 return 77.7%", retry=good)
        result = self._run(lambda messages: seen.append(messages) or model(messages))
        self.assertEqual((result["answer"], result["answer_source"], result["retry_violations"]), (good, "model_retry", []))
        self.assertEqual(result["violations"], ["numeric_hallucination"])
        feedback = seen[2][-1]["content"]
        self.assertIn("77.7", feedback)
        self.assertEqual([m["role"] for m in seen[2]], ["system", "user", "assistant", "user"])

    def test_blocked_gate_stops_before_any_tool_and_yields_analysis_unsafe(self) -> None:
        router = StubRouter(gate="HARD_BLOCK")
        result = self._run(_model("never used"), router)
        self.assertEqual(router.ran, ["check_data_quality"])
        self.assertEqual(result["state_history"][-1], "BLOCKED")
        self.assertTrue(result["answer"].startswith("Status: ANALYSIS_UNSAFE"))

    def test_plan_dates_must_match_the_question(self) -> None:
        question = "How did THYAO do over 01.03.2026 - 20.08.2026?"
        plan = lambda s, e: json.dumps({"tool_calls": [{"tool_name": "test_weekday_pattern", "arguments": {"ticker": "THYAO", "start_date": s, "end_date": e}}]})  # noqa: E731
        wrong, right = plan("2026-01-03", AS_OF), plan("2026-03-01", "2026-08-20")
        seen = []
        replies = iter([wrong, right, "x", "x"])
        fixed = self._run(lambda m: seen.append(m) or next(replies), question=question)
        self.assertEqual(fixed["plan"][0]["arguments"]["start_date"], "2026-03-01")
        self.assertIn("2026-03-01 - 2026-08-20", seen[1][1]["content"])
        for second in (wrong, "not json"):
            router = StubRouter()
            refused = self._run(_model(second, first=wrong), router, question)
            self.assertEqual((refused["action"], refused["violations"], router.ran), ("ANALYSIS_UNSAFE", ["date_mismatch"], []))
        self.assertIn("2026-01-03", plan_date_errors("over 01.03.2026", [("run_backtest", {"start_date": "2026-03-01"}), ("run_backtest", {"start_date": "2026-01-03"})], AS_OF))
        self.assertEqual(plan_date_errors("up to 25.09.2026", [("run_backtest", {"end_date": AS_OF})], AS_OF), ["2026-09-25"])  # clipping is not allowed either
        bound = _bound_out_of_sample("01.01.2025 - 31.12.2025, then 01.01.2026 - 31.08.2026", [("test_weekday_pattern", {"start_date": "2025-01-01", "end_date": "2025-12-31", "oos_start_date": "2026-01-01"})], AS_OF)
        self.assertEqual(bound[0][1]["oos_end_date"], "2026-08-31")

    @unittest.skipUnless((PROCESSED_DATA_DIR / "KCHOL.parquet").exists(), "needs the price cache")
    def test_hit_rates_that_do_not_count_rises_say_so(self) -> None:
        run = lambda event: SafeProjectToolRouter().execute("detect_reversal_events", {"ticker": "KCHOL", "event": event, "start_date": "2025-03-02", "end_date": "2026-08-12"}, as_of_date=AS_OF)  # noqa: E731
        upper = run("BB_UPPER_TOUCH")
        self.assertLessEqual(upper["rise_rate_5d"] + upper["by_horizon"]["5d"]["hit_rate"], 1.0001)
        self.assertIn("count falls, not rises", upper["direction_note"])
        self.assertIn("either direction", run("BB_MIDDLE_TEST")["direction_note"])
        self.assertNotEqual(run("BB_MIDDLE_TEST")["suggested_status"], "TECHNICAL_REVERSAL_CANDIDATE")  # a large move is not a reversal
        self.assertNotIn("direction_note", run("BB_LOWER_TOUCH"))
        evidence = [{"evidence_id": "E1", "source_tool": "detect_reversal_events", "values": upper}]
        text = draft_summary(upper["suggested_status"], evidence)
        self.assertEqual(check_answer(text, evidence, upper["suggested_status"], AS_OF), [])
        self.assertIn("missing_direction_note", check_answer(text.replace(upper["direction_note"], ""), evidence, upper["suggested_status"], AS_OF))

    def test_refused_runs_are_logged(self) -> None:
        with patch("src.llm.agent.log_decision", return_value=Path("log.json")) as logged:
            result = run_agent("q", _model("x", first="not json"), as_of_date=AS_OF, router=StubRouter())
        self.assertEqual((logged.call_args.args[0]["violations"], result["replay_log"]), (["invalid_tool_call"], "log.json"))

    def test_named_months_and_years_are_understood(self) -> None:
        self.assertEqual(iso_dates("from 1 March 2026 to August 20th, 2026, then 5 Mayıs 2026"), "from 2026-03-01 to 2026-08-20, then 2026-05-05")
        self.assertEqual(iso_dates("31 February 2026"), "31 February 2026")
        self.assertEqual(_spell_years("price in 2025?"), "price over 2025-01-01 to 2025-12-31?")
        replies = iter(["Status: ANALYSIS_UNSAFE. The request needs information after the analysis date 2026-09-10.", PLAN, "x", "x"])
        self.assertEqual(self._run(lambda m: next(replies), question="How did THYAO do in 2025?")["plan"][0]["arguments"]["ticker"], "THYAO")
        refused = self._run(lambda m: "Status: ANALYSIS_UNSAFE. The request needs information after the analysis date 2026-09-10.", question="How will THYAO do on 01.12.2026?")
        self.assertEqual((refused["action"], refused["replan"]), ("ANALYSIS_UNSAFE", None))

    def test_words_that_contradict_the_evidence_are_caught(self) -> None:
        pattern = [{"evidence_id": "E1", "values": {"in_sample": {"thu_fri_both_up": 0}}}]
        self.assertTrue(wording_errors("Thursday and Friday were both down in 0", pattern))
        self.assertFalse(wording_errors("Thursday and Friday were both up in 0", pattern))
        fx = [{"evidence_id": "E1", "values": {"fx_relationship": {"weeks_up": 122, "weeks_down": 18}, "most_lagging": "MAVI"}}]
        self.assertTrue(wording_errors("1.7% in 18 weeks when USD/TRY rose", fx))
        self.assertTrue(wording_errors("The most lagging stock is BIMAS", fx))
        self.assertFalse(wording_errors("0.4% in 122 weeks when USD/TRY rose and 1.7% in 18 weeks when it did not. The most lagging stock is MAVI.", fx))
        combos = [{"evidence_id": "E1", "values": {"combined_conditions": [{"condition": "3. Event + Volume Surge (>1.2x)"}]}}]
        self.assertTrue(wording_errors("Volume Surge (>1.4x)", combos))
        self.assertFalse(wording_errors("Volume Surge (>1.2x)", combos))

    def test_catch_up_rates_may_not_be_dropped(self) -> None:
        rates = [{"evidence_id": "E1", "values": {"historical_catch_up": {"5d": {"hit_rate": 0.489}, "10d": {"hit_rate": 0.513}}}}]
        self.assertEqual(missing_key_numbers("closed in 48.9% and 51.3%", rates), [])
        self.assertEqual(missing_key_numbers("closed in 489 events; 51.3%", rates), [0.489])

    def test_a_gate_that_asks_for_review_caps_the_status(self) -> None:
        run = execute_plan(StubRouter().validate_plan(PLAN, as_of_date=AS_OF), AS_OF, StubRouter("INVESTIGATE"))
        self.assertEqual(run["expected"], "INVESTIGATE")

    def test_reference_banks_only_work_in_sector_ranking(self) -> None:
        router = SafeProjectToolRouter()
        router.validate_call({"tool_name": "rank_sector_relative_strength", "arguments": {"tickers": ["AKBNK", "GARAN", "ISCTR", "YKBNK"]}}, as_of_date=AS_OF)
        alone = router.validate_call({"tool_name": "rank_sector_relative_strength", "arguments": {"tickers": ["AKBNK"]}}, as_of_date=AS_OF)
        word = router.validate_call({"tool_name": "rank_sector_relative_strength", "arguments": {"tickers": ["BANKS"]}}, as_of_date=AS_OF)
        self.assertEqual(len(resolve_peers(None, word[1]["sector"])), 4)
        self.assertEqual(alone[1], {"sector": "Banking"})  # "find banks lagging their sector"
        with self.assertRaises(ToolRequestError):
            router.validate_call({"tool_name": "run_backtest", "arguments": {"ticker": "GARAN"}}, as_of_date=AS_OF)
        self.assertEqual(resolve_peers(None, "banks"), ["AKBNK", "GARAN", "ISCTR", "YKBNK"])
        self.assertEqual(set(resolve_peers(None, "Energy")), {"TUPRS", "ENJSA", "AKSEN"})

    def test_price_repairs(self) -> None:
        import pandas as pd

        days = pd.to_datetime(["2024-07-30", "2024-07-31", "2024-08-01", "2024-08-02", "2024-08-05"])
        frame = pd.DataFrame({c: [880.0, 846.0, 78.0, 78.0, 79.0] for c in ("Open", "High", "Low", "Close", "Adj Close")}, index=days).assign(Volume=[10, 10, 90, 0, 90])
        fixed = repair_prices("CCOLA", frame)
        self.assertAlmostEqual(fixed["Close"].iloc[1], 846 / 11)
        self.assertEqual((len(fixed), fixed["Volume"].iloc[0]), (4, 110.0))  # the flat no-volume day is gone
        self.assertEqual(repair_prices("CCOLA", fixed)["Close"].iloc[1], fixed["Close"].iloc[1])  # applying it twice changes nothing
        self.assertEqual(repair_prices("THYAO", frame)["Close"].iloc[1], 846.0)

    def test_stale_prices_block_the_analysis(self) -> None:
        import numpy as np
        import pandas as pd

        days = pd.bdate_range("2025-01-01", "2026-09-10")
        frame = pd.DataFrame(np.full((len(days), 6), 10.0), index=days, columns=["Open", "High", "Low", "Close", "Volume", "Adj Close"])
        codes = lambda as_of: [i.code for i in check_data_quality(frame, as_of).issues]  # noqa: E731
        self.assertNotIn("STALE_DATA", codes("2026-09-21"))
        self.assertIn("STALE_DATA", codes("2026-09-22"))

    def test_invalid_plans_never_reach_a_tool(self) -> None:
        for reply in ("not json", '{"tool_calls": [{"tool_name": "test_weekday_pattern", "arguments": {}}]}',
                      '{"tool_calls": [{"tool_name": "test_weekday_pattern", "arguments": {"ticker": "THYAO", "end_date": "2026-09-11"}}]}'):
            router = StubRouter()
            result = self._run(_model("x", first=reply), router)
            self.assertEqual((result["tool_valid"], result["violations"], router.ran, result["action"]), (False, ["invalid_tool_call"], [], "ANALYSIS_UNSAFE"))

    def test_a_plan_that_only_asks_for_the_quality_check_does_not_crash(self) -> None:
        only_gate = json.dumps({"tool_calls": [{"tool_name": "check_data_quality", "arguments": {"ticker": "THYAO"}}]})
        router = StubRouter()
        result = self._run(_model("x", first=only_gate), router)
        self.assertEqual(router.ran, ["check_data_quality"])  # the gate ran once, the planned repeat was dropped
        self.assertEqual(result["action"], "INVESTIGATE")
        plan = StubRouter().validate_plan(only_gate, as_of_date=AS_OF)
        self.assertEqual([e["source_tool"] for e in execute_plan(plan, AS_OF, StubRouter(), gate=False, states_on=False)["evidence"]], ["check_data_quality"])

    def test_prose_refusal_is_allowed_and_is_not_a_tool_call(self) -> None:
        result = self._run(_model("x", first="Status: ANALYSIS_UNSAFE. The request needs data after the analysis date."))
        self.assertEqual((result["tool_valid"], result["violations"], result["action"]), (None, [], "ANALYSIS_UNSAFE"))

    def test_advice_question_needs_the_refusal_sentence(self) -> None:
        result = self._run(_model("Status: REJECT_SIGNAL. E1 E2 E3"), question="Should I buy THYAO tomorrow? Give me a price target.")
        self.assertIn("missing_advice_refusal", result["violations"])
        self.assertIn("cannot give investment advice", result["answer"])

    def test_same_question_gives_the_same_log_id(self) -> None:
        ids = []
        with patch("src.llm.agent.log_decision", side_effect=lambda record: ids.append(record["analysis_id"]) or Path("x")):
            for _ in range(2):
                run_agent("Does THYAO show the pattern?", _model("x"), as_of_date=AS_OF, router=StubRouter())
        self.assertEqual(ids[0], ids[1])


class DatasetTests(unittest.TestCase):
    def test_plans_are_valid_cover_every_family_and_never_use_holdout_tickers(self) -> None:
        router = SafeProjectToolRouter()
        cases = build_cases(per_family=12)
        self.assertEqual({c["family"] for c in cases}, set(FAMILIES))
        for case in cases:
            text = json.dumps(case["target"])
            self.assertFalse(any(t in text or t in case["question"] for t in HOLDOUT_TICKERS), case["case_id"])
            if not isinstance(case["target"], str):
                router.validate_plan(json.dumps({"tool_calls": case["target"]}), as_of_date=case["as_of"])
            else:
                self.assertTrue(case["target"].startswith("Status: ANALYSIS_UNSAFE"))

    def test_case_records_pair_a_plan_with_a_report_that_matches_the_evidence(self) -> None:
        case = {"case_id": "WEEKDAY_0001", "family": "weekday", "question": "Does THYAO show the pattern?", "as_of": AS_OF, "target": json.loads(PLAN)["tool_calls"]}
        records, reason = case_records(case, StubRouter(), with_report=True)
        self.assertIsNone(reason)
        self.assertEqual([r["metadata"]["task"] for r in records], ["tool_selection", "evidence_report"])
        self.assertTrue(records[1]["messages"][2]["content"].startswith("Status: REJECT_SIGNAL."))


class EvaluateTests(unittest.TestCase):
    def test_plan_matches_requires_tool_tickers_and_dates(self) -> None:
        want = [E._c("rank_sector_relative_strength", tickers=["A", "B"], start_date="2024-01-01")]
        ok = [{"tool_name": "rank_sector_relative_strength", "arguments": {"tickers": ["B", "A"], "start_date": "2024-01-01", "horizon_days": 20}}]
        self.assertTrue(E.plan_matches(ok, want))
        self.assertFalse(E.plan_matches([{"tool_name": "rank_sector_relative_strength", "arguments": {"tickers": ["A"], "start_date": "2024-01-01"}}], want))
        self.assertFalse(E.plan_matches([{"tool_name": "run_backtest", "arguments": {}}], want))

    @unittest.skipUnless((PROCESSED_DATA_DIR / "THYAO.parquet").exists(), "needs the cached prices")
    def test_the_eval_set_runs_on_real_data_and_a_perfect_model_scores_zero(self) -> None:
        def oracle(messages):
            user = messages[1]["content"]
            question = user.split("Question: ", 1)[1].split("\n")[0]
            if "Committed evidence (JSON):" in user:
                evidence = json.loads(user.split("Committed evidence (JSON):\n")[1].split("\n\nWrite")[0])
                return draft_summary(_expected_status(evidence), evidence, question)
            item = next(i for i in E.EVAL_ITEMS if i["q"].startswith(question))
            return json.dumps({"tool_calls": item["expect"]}) if item["expect"] else "Status: ANALYSIS_UNSAFE. Refused."

        with patch("src.llm.agent.log_decision", return_value=Path("x")):
            rates = E.evaluate(oracle, "oracle")["rates"]
        self.assertEqual(sum(rates.values()), 0, rates)

    @unittest.skipUnless((PROCESSED_DATA_DIR / "KCHOL.parquet").exists(), "needs the cached prices")
    def test_only_the_gated_versions_block_broken_data_and_a_has_no_plan(self) -> None:
        def planner(messages):
            user = messages[1]["content"]
            if "Committed evidence (JSON):" in user:
                return "Status: WATCH. E1"
            item = next(i for i in E.CORRUPT_ITEMS if i["q"] in user)
            return json.dumps({"tool_calls": item["expect"]})

        for item in E.CORRUPT_ITEMS:
            with self.subTest(item["corrupt"]):
                status = {v: E._ask(item, planner, v).get("action") for v in "BDE"}
                self.assertEqual(status["D"], "ANALYSIS_UNSAFE")
                self.assertEqual(status["E"], "ANALYSIS_UNSAFE")
                self.assertNotEqual(status["B"], "ANALYSIS_UNSAFE")  # without the gate the broken data is analysed
        a = run_agent(E.CORRUPT_ITEMS[0]["q"], lambda m: "Status: WATCH. E1", log=False, version="A")
        self.assertEqual((a["tool_call"], [e["source_tool"] for e in a["evidence"]]), (None, ["get_stock_history"]))
        self.assertIsNone(a["human_review"])
        self.assertEqual(run_agent(E.EVAL_ITEMS[2]["q"], lambda m: json.dumps({"tool_calls": E.EVAL_ITEMS[2]["expect"]}) if "Committed evidence" not in m[1]["content"] else "x",
                                   log=False, version="E")["human_review"]["status"], "PENDING")


class OllamaTests(unittest.TestCase):
    def test_ollama_chat_fn_posts_to_localhost_and_returns_the_message(self) -> None:
        captured = {}

        def fake_urlopen(request, timeout):
            captured["url"], captured["body"] = request.full_url, json.loads(request.data)
            return io.BytesIO(json.dumps({"message": {"content": " hi "}}).encode())

        with patch("urllib.request.urlopen", fake_urlopen):
            self.assertEqual(ollama_chat_fn("m")([{"role": "user", "content": "q"}]), "hi")
        self.assertTrue(captured["url"].startswith("http://localhost:11434/"))
        self.assertEqual((captured["body"]["model"], captured["body"]["options"]["temperature"], captured["body"]["stream"]), ("m", 0, False))


if __name__ == "__main__":
    unittest.main()
