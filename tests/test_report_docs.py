"""The written deliverables must not drift from the code and data they describe."""

import unittest
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR
from src.fundamentals import CURATED_FUNDAMENTAL_RECORDS
from src.context.news import NEWS_COLUMNS
from src.universe import get_universe_df

ROOT = Path(__file__).resolve().parents[1]
DICTIONARY = (ROOT / "reports" / "01_veri_sozlugu.md").read_text(encoding="utf-8")


def undocumented(columns) -> list[str]:
    return [c for c in columns if f"`{c}`" not in DICTIONARY]


class DataDictionaryTest(unittest.TestCase):
    def test_universe_and_news_columns_are_documented(self) -> None:
        self.assertEqual(undocumented(list(get_universe_df().columns) + NEWS_COLUMNS), [])

    def test_macro_and_fundamental_headers_are_documented(self) -> None:
        files = sorted((DATA_DIR / "macro").glob("*.csv")) + sorted((DATA_DIR / "fundamentals").glob("*.csv"))
        if not files:
            self.skipTest("no local data files")
        for path in files:
            with self.subTest(file=path.name):
                self.assertEqual(undocumented(pd.read_csv(path, nrows=0).columns), [])
                self.assertIn(path.name, DICTIONARY)

    def test_price_and_indicator_columns_are_documented(self) -> None:
        from src.data_pipeline import get_stock_history
        from src.indicators import calculate_all_indicators

        try:
            frame = get_stock_history("ASELS")
        except Exception:
            self.skipTest("no local price cache")
        self.assertEqual(undocumented(calculate_all_indicators(frame).columns), [])


class SubmissionCleanupTest(unittest.TestCase):
    def test_ollama_route_is_described_in_one_place(self) -> None:
        notebooks = (ROOT / "notebooks" / "README.md").read_text(encoding="utf-8")
        self.assertIn("Route A", notebooks)
        self.assertIn("Route B", notebooks)
        self.assertNotIn("not run in this repo", notebooks)

    def test_test_results_show_the_current_adapter(self) -> None:
        text = (ROOT / "reports" / "test_sonuclari.md").read_text(encoding="utf-8")
        self.assertIn("r=32", text)
        self.assertNotIn("0,583 | 0,000", text)  # the old adapter's guard rate


class FundamentalRecordsTest(unittest.TestCase):
    def test_every_record_has_a_kap_source_and_consistent_numbers(self) -> None:
        for r in CURATED_FUNDAMENTAL_RECORDS:
            self.assertGreater(r["kap_index"], 1_000_000)
            self.assertEqual(r["kap_published_at"][:10], r["kap_disclosure_date"])
            self.assertAlmostEqual(r["ebitda"] / r["revenue"], r["ebitda_margin"], places=3)
            self.assertTrue(-1 < r["ebitda_margin"] < 1 and 1_000 < r["revenue"] < 2_000_000, r)  # a wrong unit would show here
        keys = [(r["ticker"], r["period"]) for r in CURATED_FUNDAMENTAL_RECORDS]
        self.assertEqual(len(keys), len(set(keys)))
        known = {(r["ticker"], r["period"]): r["revenue"] for r in CURATED_FUNDAMENTAL_RECORDS}
        self.assertEqual(known[("TUPRS", "2025Q3")], 220665.8)  # three-month column of KAP filing 1510162


class RagFileTest(unittest.TestCase):
    def test_rag_file_states_no_rag_and_matches_the_code(self) -> None:
        import importlib.util

        from src.llm.training_data import DEFAULT_SYSTEM_PROMPT, project_tool_definitions

        spec = importlib.util.spec_from_file_location("make_rag_file", Path("scripts/make_rag_file.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        rag = module.build()
        self.assertIs(rag["retrieval_augmented_generation"], False)
        self.assertEqual(rag["procedural_memory"]["system_prompt"], DEFAULT_SYSTEM_PROMPT)
        self.assertEqual(rag["procedural_memory"]["tool_definitions"], project_tool_definitions())
        docs = {d["id"]: d for d in rag["documents"]}
        self.assertTrue(all({"memory_type", "path", "source"} <= d.keys() for d in docs.values()))
        self.assertEqual(docs["quarterly_fundamentals"]["tickers"], sorted({r["ticker"] for r in CURATED_FUNDAMENTAL_RECORDS}))
        self.assertTrue(all(isinstance(i, int) for i in docs["quarterly_fundamentals"]["source"]["kap_reference"]))
        self.assertEqual(docs["quarterly_fundamentals"]["content"], CURATED_FUNDAMENTAL_RECORDS)
        self.assertEqual(len(docs["study_universe"]["content"]["universe"]), 30)
        self.assertEqual(len(docs["macro_tuik_cpi"]["content"]), docs["macro_tuik_cpi"]["rows"])
        for d in rag["knowledge_documents"]:  # the text is the document's own, word for word
            self.assertIn(d["text"], (ROOT / d["source"]["path"]).read_text(encoding="utf-8"))
            self.assertIs(d["used_by_model_at_run_time"], False)
        self.assertEqual(len({d["id"] for d in rag["knowledge_documents"]}), len(rag["knowledge_documents"]))
        self.assertEqual(docs["news_events"]["rows"], 0)


def _script(name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SubmissionScriptsTest(unittest.TestCase):
    def test_fine_tuning_config_is_read_from_the_adapter_files(self) -> None:
        import json
        import tempfile

        make = _script("make_submission")
        with tempfile.TemporaryDirectory(dir=ROOT / "data") as tmp:
            adapter = Path(tmp)
            (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen3-4B", "r": 32, "lora_alpha": 64}), encoding="utf-8")
            (adapter / "adapter_model.safetensors").write_bytes(b"abc")
            config = make.fine_tuning_config(adapter)
            self.assertEqual((config["lora"]["r"], config["lora"]["lora_alpha"], config["training"]), (32, 64, None))
            self.assertEqual(config["inference_decoding"]["temperature"], 0)
            weights = make.attachment(adapter / "adapter_model.safetensors", "w")
            self.assertEqual(weights["sha256"], "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
            self.assertFalse(make.attachment(adapter / "none.json", "x")["present"])

    def test_run_scenarios_writes_one_traced_record_per_scenario(self) -> None:
        import json
        import sys
        import tempfile
        from unittest.mock import patch

        run = _script("run_scenarios")
        fake = lambda messages: "Status: INVESTIGATE. Not enough evidence."  # noqa: E731 - a prose answer: no tools, no data needed
        fake.meta = {"base_model": "fake", "temperature": 0, "seed": None}
        with tempfile.TemporaryDirectory(dir=ROOT / "data") as tmp:
            out = Path(tmp) / "traces.json"
            with patch("src.llm.agent.local_chat_fn", return_value=fake), patch("src.llm.agent.log_decision", return_value=Path("x")), \
                    patch.object(sys, "argv", ["run_scenarios.py", "--output", str(out)]):
                self.assertEqual(run.main(), 0)
            data = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(len(data["records"]), 5)
        self.assertEqual(data["model"]["base_model"], "fake")
        first = data["records"][0]
        self.assertEqual((first["scenario"], first["answer_source"]), ("Sector laggard", "model"))
        self.assertEqual(first["trace"]["model_calls"][0]["messages"][0]["role"], "system")


if __name__ == "__main__":
    unittest.main()
