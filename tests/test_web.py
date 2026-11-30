from __future__ import annotations

import json
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from src.llm.web import RECORDED, Job, SAMPLES, make_server, recorded_runs, ui_payload


def _result(**over):
    base = {"question": "q", "as_of_date": "2026-09-10", "action": "INVESTIGATE", "plan": [{"tool_name": "run_backtest", "arguments": {}}],
            "evidence": [{"evidence_id": "E1", "source_tool": "check_data_quality", "values": {"warnings": []}}],
            "raw_answer": "Status: INVESTIGATE. E1", "answer": "Status: INVESTIGATE. E1", "violations": []}
    return {**base, **over}


class PayloadTests(unittest.TestCase):
    def test_clean_answer_splits_status_and_passes_all_checks(self) -> None:
        p = ui_payload(_result())
        self.assertEqual((p["status"], p["answer"], p["guard_replaced"]), ("INVESTIGATE", "E1", False))
        self.assertTrue(all(c["ok"] for c in p["checks"]))
        self.assertIsNone(p["raw_answer"])

    def test_guard_replacement_is_visible(self) -> None:
        p = ui_payload(_result(raw_answer="Status: WATCH. 99.9%", violations=["numeric_hallucination"], answer_source="harness_template", retry_answer="Status: WATCH. 98%"))
        self.assertEqual((p["answer_source"], p["retry_answer"]), ("harness_template", "Status: WATCH. 98%"))
        self.assertTrue(p["guard_replaced"])
        self.assertEqual(p["raw_answer"], "Status: WATCH. 99.9%")
        self.assertFalse(next(c for c in p["checks"] if c["label"].startswith("Every number"))["ok"])

    def test_trace_is_passed_to_the_page_json_safe(self) -> None:
        trace = {"model": {"temperature": 0}, "model_calls": [], "tool_calls": [{"output": {"x": float("nan")}}]}
        p = ui_payload(_result(trace=trace))
        self.assertIsNone(p["trace"]["tool_calls"][0]["output"]["x"])
        json.loads(json.dumps(p, allow_nan=False))  # the browser's JSON.parse rejects NaN
        self.assertIsNone(ui_payload(_result())["trace"])

    def test_a_refused_plan_shows_no_checks(self) -> None:
        for violation in ("invalid_tool_call", "date_mismatch"):
            p = ui_payload(_result(action="ANALYSIS_UNSAFE", raw_answer="{}", evidence=[], violations=[violation], answer_source="harness_refusal", replan={"date_errors": ["2026-01-03"]}))
            self.assertEqual((p["checks"], p["replan"]["date_errors"]), ([], ["2026-01-03"]))
        p = ui_payload(_result(violations=["numeric_hallucination"], retry_answer="x", retry_violations=[], final_violations=[]))
        row = next(c for c in p["checks"] if c["label"].startswith("Every number"))
        self.assertEqual((row["ok"], row["retry_ok"], row["final_ok"]), (False, True, True))

    def test_rules_that_do_not_apply_are_not_shown_as_passed(self) -> None:
        applies = lambda **over: [c["applies"] for c in ui_payload(_result(**over))["checks"] if c["label"].startswith(("Advice", "The meaning"))]  # noqa: E731
        self.assertEqual(applies(), [False, False])
        self.assertEqual(applies(question="Should I buy EREGL?"), [True, False])
        note = [{"evidence_id": "E1", "source_tool": "detect_reversal_events", "values": {"direction_note": "x"}}]
        self.assertEqual(applies(evidence=note), [False, True])

    def test_blocked_request_has_no_checks(self) -> None:
        p = ui_payload(_result(action="ANALYSIS_UNSAFE", raw_answer=None, plan=[], evidence=[], answer="Status: ANALYSIS_UNSAFE. No data."))
        self.assertEqual((p["checks"], p["guard_replaced"], p["status"]), ([], False, "ANALYSIS_UNSAFE"))


class ServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = make_server(lambda q: {"echo": q}, port=0)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def _post(self, data: bytes) -> tuple[int, dict]:
        try:
            with urlopen(Request(f"{self.base}/api/ask", data, {"Content-Type": "application/json"})) as r:
                return r.status, json.loads(r.read())
        except HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_page_samples_and_ask(self) -> None:
        page = urlopen(self.base + "/").read()
        self.assertIn(b"BIST research assistant", page)
        self.assertIn(b"Analysis date 2026-09-10", page)  # filled from the server's analysis date
        self.assertEqual(len(json.loads(urlopen(self.base + "/api/samples").read())), 5)
        self.assertEqual(self._post(json.dumps({"question": " hi "}).encode()), (200, {"echo": "hi"}))

    def test_recorded_runs_and_raw_file(self) -> None:
        runs = json.loads(urlopen(self.base + "/api/recorded").read())
        self.assertEqual([r["scenario"] for r in runs], [name for name, _ in SAMPLES])
        self.assertTrue(all(r["trace"]["data"]["sha256"] and r["trace"]["model"]["seed"] == 42 for r in runs))
        self.assertEqual(urlopen(self.base + "/api/recorded.json").read(), RECORDED.read_bytes())
        self.assertEqual(self._post(json.dumps({"question": runs[0]["question"]}).encode()), (200, {"echo": runs[0]["question"]}))  # a known question still goes to the model
        self.assertEqual(recorded_runs(RECORDED.with_name("missing.json")), [])

    def test_status_stop_and_one_run_at_a_time(self) -> None:
        started, job = threading.Event(), Job()

        def slow(q: str) -> dict:
            job.step("plan_tools")
            started.set()
            job.cancel.wait(5)
            job.step("write_summary")
            return {"echo": q}

        server = make_server(slow, port=0, job=job)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.base, out = f"http://127.0.0.1:{server.server_address[1]}", []
        asker = threading.Thread(target=lambda: out.append(self._post(b'{"question": "a"}')))
        asker.start()
        started.wait(5)
        self.assertEqual(json.loads(urlopen(self.base + "/api/status").read())["running"]["step"], "plan_tools")
        self.assertEqual(self._post(b'{"question": "b"}')[0], 409)
        urlopen(Request(self.base + "/api/cancel", b"{}")).read()
        asker.join(5)
        self.assertEqual(out[0][0], 409)
        self.assertIsNone(json.loads(urlopen(self.base + "/api/status").read())["running"])
        self.assertIsNone(json.loads(urlopen(self.base + "/api/last").read()))
        server.shutdown()
        server.server_close()

    def test_bad_requests_are_rejected(self) -> None:
        self.assertEqual(self._post(b"not json")[0], 400)
        self.assertEqual(self._post(json.dumps({"question": "  "}).encode())[0], 400)
        self.assertEqual(self._post(json.dumps({"question": "x" * 1600}).encode())[0], 400)


if __name__ == "__main__":
    unittest.main()
