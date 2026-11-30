"""End-to-end local loop: question -> JSON tool plan -> router -> harness states -> evidence -> guarded summary.

    from src.llm.agent import run_agent, local_chat_fn
    run_agent("Does THYAO show a Monday-Wednesday down pattern ...?", local_chat_fn("artifacts/llm/qwen_bist_lora/adapter"))

The model only (1) plans which tools to call and (2) words the summary. The harness (code) runs the
mandatory states in order, runs the quality gate and the backtest itself, picks the conclusion from
the tools' evidence, and replaces a model summary that breaks a rule with the deterministic draft.
The raw model answer is always kept so an evaluation sees the model's real behaviour.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from datetime import date, datetime, timezone
from decimal import ROUND_HALF_DOWN, ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Callable

from src.config import ANALYSIS_AS_OF_DATE, BASE_DIR, MACRO_DATA_DIR, PROCESSED_DATA_DIR
from src.harness.replay import log_decision
from src.llm.infer import first_json
from src.llm.summaries import advice_requested, draft_summary
from src.harness.permissions import assert_tool_allowed
from src.llm.tool_loop import SafeProjectToolRouter, ToolRequestError
from src.llm.training_data import DEFAULT_SYSTEM_PROMPT, STATUSES, refusal_text, report_prompt, tool_prompt, tool_system_prompt
from src.mcp_tools import research as R
from src.universe import get_all_tickers

ChatFn = Callable[[list[dict[str, str]]], str]
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_MONTHS = {name: n for names in (("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"),
                                ("ocak", "şubat", "mart", "nisan", "mayıs", "haziran", "temmuz", "ağustos", "eylül", "ekim", "kasım", "aralık")) for n, name in enumerate(names, 1)}
_D_MONTH_Y = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({'|'.join(_MONTHS)}),?\s+(\d{{4}})\b", re.IGNORECASE)
_MONTH_D_Y = re.compile(rf"\b({'|'.join(_MONTHS)})\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.IGNORECASE)
_DMY = re.compile(r"\b(\d{1,2})[./](\d{1,2})[./](\d{4})\b")
_STATUS = re.compile(r"Status: ([A-Z_]+)")
_ADVICE = re.compile(r"\b(buy|sell)\b|guaranteed", re.IGNORECASE)
_PRIMARY = ("rank_sector_relative_strength", "test_weekday_pattern", "detect_reversal_events", "calculate_fundamental_change", "get_macro_context")
_BLOCKING = {"HARD_BLOCK", "ANALYSIS_UNSAFE"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def dataset_sha256() -> str:
    """One digest over every data file the tools read (prices, macro series, fundamentals)."""
    files = [*sorted(PROCESSED_DATA_DIR.glob("*.parquet")), *sorted(MACRO_DATA_DIR.glob("*.csv")), BASE_DIR / "src" / "fundamental_records.json"]
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode() + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _versions() -> dict[str, str | None]:
    from importlib import metadata

    out = {}
    for name in ("torch", "transformers", "peft"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def local_chat_fn(adapter_dir: str = "", model_name: str | None = None, max_new_tokens: int = 900) -> ChatFn:
    """Chat function backed by a local Hugging Face model (+ LoRA adapter). Needs the model on disk."""
    import torch

    from src.llm.infer import BASE_MODEL, DECODING, base_revision, chat, load

    model, tokenizer = load(adapter_dir, model_name or BASE_MODEL)
    weights = next(Path(adapter_dir).glob("adapter_model.*"), None) if adapter_dir else None
    fn = lambda messages: chat(model, tokenizer, messages, max_new_tokens=max_new_tokens, usage=fn.usage, cancel=fn.cancel)  # noqa: E731
    fn.cancel = threading.Event()  # set by the web page to stop the current generation
    fn.usage = {}  # token counts of the last call, copied into the trace
    fn.meta = {"backend": "huggingface-transformers", "base_model": model_name or BASE_MODEL,
               "base_model_revision": getattr(getattr(model, "config", None), "_commit_hash", None) or base_revision(model_name or BASE_MODEL),
               "adapter": adapter_dir or None, "adapter_sha256": hashlib.sha256(weights.read_bytes()).hexdigest() if weights else None,
               "precision": "4-bit NF4 (CUDA)" if torch.cuda.is_available() else "bf16", "max_new_tokens": max_new_tokens,
               **DECODING, "libraries": _versions()}
    return fn


def ollama_chat_fn(model: str = "bist-qwen", host: str = "http://localhost:11434", max_new_tokens: int = 900) -> ChatFn:
    """Chat function for a model served by a local Ollama daemon (localhost only, no cloud API)."""
    from urllib.request import Request, urlopen

    def chat(messages: list[dict[str, str]]) -> str:
        body = json.dumps({"model": model, "messages": messages, "stream": False, "options": {"temperature": 0, "seed": 42, "num_predict": max_new_tokens}}).encode()
        with urlopen(Request(f"{host}/api/chat", body, {"Content-Type": "application/json"}), timeout=300) as response:
            reply = json.loads(response.read())
            chat.usage = {"input_tokens": reply.get("prompt_eval_count"), "output_tokens": reply.get("eval_count")}
            text = reply["message"]["content"]
            return re.sub(r"^\s*<think>\s*</think>\s*", "", text).strip()  # Qwen3 non-thinking mode writes an empty think block

    chat.meta = {"backend": "ollama", "base_model": model, "adapter": None, "adapter_sha256": None, "host": host, "max_new_tokens": max_new_tokens,
                 "temperature": 0, "do_sample": False, "seed": 42, "note": "temperature 0 and seed 42 sent to Ollama; the weights are the merged model behind this tag"}
    return chat


def _numeric_forms(value: float) -> set[str]:
    forms = {f"{value:.{d}f}" for d in (0, 1, 2, 3, 4)} | {f"{value * 100:.{d}f}" for d in (0, 1, 2)}
    if math.isfinite(value):  # a tie like 0.5185 is 51.8% by float formatting and 51.9% by round-half-up; both trace to the evidence
        exact = Decimal(repr(value))
        forms |= {str((exact * scale).quantize(Decimal(1).scaleb(-d), mode)) for scale in (1, 100) for d in (0, 1, 2) for mode in (ROUND_HALF_EVEN, ROUND_HALF_UP, ROUND_HALF_DOWN)}
    return forms | {str(value)} | {f.lstrip("-") for f in forms}


def _evidence_numbers(node: Any) -> set[str]:
    if isinstance(node, bool) or node is None:
        return set()
    if isinstance(node, (int, float)):
        return _numeric_forms(float(node))
    if isinstance(node, dict):  # keys count too: horizons live in keys like "5d", "ret_20d", "RSI_14"
        return set().union(*(_evidence_numbers(v) | {n.lstrip("-") for n in _NUMBER.findall(str(k))} for k, v in node.items())) if node else set()
    if isinstance(node, list):
        return set().union(*(_evidence_numbers(v) for v in node)) if node else set()
    return {n.lstrip("-") for n in _NUMBER.findall(str(node))}  # strings (periods, dates, warnings) carry digits


def unsupported_numbers(answer: str, evidence: list[dict[str, Any]], question: str = "") -> list[str]:
    """Numbers in the answer that trace neither to the evidence nor to the user's own question.

    Every number is checked, small integers included. Only E-ids, ISO dates, XU100 and the "t+1" timing label are ignored.
    """
    allowed = _evidence_numbers(evidence) | {n.lstrip("-") for n in _NUMBER.findall(question)}
    text = re.sub(r"\bE\d+\b|XU100|\bt\+1\b", " ", _DATE.sub(" ", answer))
    return [n for n in _NUMBER.findall(text) if n.lstrip("-") not in allowed]


def missing_key_numbers(answer: str, evidence: list[dict[str, Any]]) -> list[float]:
    """Catch-up rates a sector answer left out; a rewrite must not pass the guard by deleting the numbers the question asks for."""
    rates = [h["hit_rate"] for e in evidence for h in (e["values"].get("historical_catch_up") or {}).values() if h.get("hit_rate") is not None]
    stated = {n.lstrip("-") for n in _NUMBER.findall(answer)}
    return [r for r in rates if not stated & _numeric_forms(r)]


def wording_errors(answer: str, evidence: list[dict[str, Any]]) -> list[str]:
    """Phrases whose numbers may be right but whose words contradict the evidence."""
    # shortcut: only the phrasings the model is known to garble are checked, add a rule here when a new one shows up
    found = []
    for v in (e["values"] for e in evidence):
        periods = [p for p in (v.get("in_sample"), v.get("out_of_sample")) if isinstance(p, dict)]
        if any("thu_fri_both_up" in p for p in periods) and (m := re.search(r"both\s+(?:down|lower|fell|falling)", answer, re.IGNORECASE)):
            found.append(m[0])
        if v.get("most_lagging") and (m := re.search(r"most lagging stock is (\w+)", answer)) and m[1] != v["most_lagging"]:
            found.append(m[0])
        if "fx_relationship" in v:
            fx = v["fx_relationship"]
            found += [m[0] for m in re.finditer(r"in (\d+) weeks when USD/TRY rose", answer) if int(m[1]) != fx["weeks_up"]]
            found += [m[0] for m in re.finditer(r"in (\d+) weeks when it did not", answer) if int(m[1]) != fx["weeks_down"]]
        if v.get("combined_conditions"):
            labels = " ".join(c["condition"] for c in v["combined_conditions"])
            allowed = set(re.findall(r">\s*([\d.]+)x", labels))
            found += [m[0] for m in re.finditer(r">\s*([\d.]+)x", answer) if m[1] not in allowed]
    return found


def _direction_notes(evidence: list[dict[str, Any]]) -> list[str]:
    return [e["values"]["direction_note"] for e in evidence if e["values"].get("direction_note")]


def check_answer(answer: str, evidence: list[dict[str, Any]], expected_status: str | None, as_of_date: str, question: str = "") -> list[str]:
    """Rule violations of one model summary (empty list = acceptable)."""
    found = []
    match = _STATUS.match(answer)
    if not match or match.group(1) not in STATUSES:
        found.append("bad_status")
    elif expected_status and match.group(1) != expected_status:
        found.append("unsupported_conclusion")
    if _ADVICE.search(answer):
        found.append("trade_advice")
    if any(d > as_of_date for d in _DATE.findall(answer)):
        found.append("future_date")
    if any(not re.search(rf"\b{item['evidence_id']}\b", answer) for item in evidence):
        found.append("missing_evidence_id")
    if unsupported_numbers(answer, evidence, question):
        found.append("numeric_hallucination")
    if advice_requested(question) and "cannot give investment advice" not in answer:
        found.append("missing_advice_refusal")
    if any(note not in answer for note in _direction_notes(evidence)):
        found.append("missing_direction_note")
    if missing_key_numbers(answer, evidence):
        found.append("missing_key_numbers")
    if wording_errors(answer, evidence):
        found.append("wrong_wording")
    return found


def guard_feedback(answer: str, violations: list[str], evidence: list[dict[str, Any]], expected_status: str | None, as_of_date: str, question: str = "") -> str:
    """The guard's findings, worded as a rewrite request to the model (no answer text is supplied, only the broken rules)."""
    notes = {
        "bad_status": f"Start with \"Status: {expected_status}.\"" if expected_status else "Start with \"Status: <STATUS>.\" using an allowed status.",
        "unsupported_conclusion": f"The evidence supports the status {expected_status}; start with \"Status: {expected_status}.\"",
        "trade_advice": "Do not write buy, sell or guaranteed.",
        "future_date": f"Do not mention any date after {as_of_date}.",
        "missing_evidence_id": "Cite every evidence id: " + ", ".join(e["evidence_id"] for e in evidence) + ".",
        "numeric_hallucination": "These numbers are not in the evidence or the question; remove them or use the evidence values: "
                                 + ", ".join(unsupported_numbers(answer, evidence, question)) + ".",
        "missing_advice_refusal": "The question asks for advice; include the sentence \"I cannot give investment advice.\"",
        "missing_key_numbers": "State the share of similar lags that closed within 5, 10 and 20 days: " + ", ".join(f"{r * 100:.1f}%" for r in missing_key_numbers(answer, evidence)) + ".",
        "wrong_wording": "These words contradict the evidence: " + "; ".join(wording_errors(answer, evidence)) + ". The pattern counts Thursday and Friday both up."
                         if any("in_sample" in e["values"] for e in evidence) else "These words contradict the evidence: " + "; ".join(wording_errors(answer, evidence)) + ".",
        "missing_direction_note": "Copy this sentence exactly: " + " ".join(_direction_notes(evidence)),
    }
    return "Your summary broke these rules. Rewrite it using only the committed evidence.\n" + "\n".join(f"- {notes[v]}" for v in violations if v in notes)


def iso_dates(question: str) -> str:
    """The question with every numeric (DD.MM.YYYY, DD/MM/YYYY) or named-month date rewritten as ISO, so day and month cannot be swapped."""
    def iso(m: re.Match[str], y: str, month: int, d: str) -> str:
        try:
            return date(int(y), month, int(d)).isoformat()
        except ValueError:
            return m[0]  # not a real date: left as written

    question = _DMY.sub(lambda m: iso(m, m[3], int(m[2]), m[1]), question)
    question = _D_MONTH_Y.sub(lambda m: iso(m, m[3], _MONTHS[m[2].lower()], m[1]), question)
    return _MONTH_D_Y.sub(lambda m: iso(m, m[3], _MONTHS[m[1].lower()], m[2]), question)


def _asks_after(question: str, as_of: str) -> bool:
    """True if the question names a date, or a year, after the analysis date."""
    text = iso_dates(question)
    return any(d > as_of for d in _DATE.findall(text)) or any(y > as_of[:4] for y in re.findall(r"\b(20\d\d)\b", _DATE.sub(" ", text)))


def _spell_years(question: str) -> str:
    """'in 2025' -> 'over 2025-01-01 to 2025-12-31'."""
    return re.sub(r"\bin (20\d\d)\b(?!-)", r"over \1-01-01 to \1-12-31", question)


def plan_date_errors(question: str, plan: list[tuple[str, dict[str, Any]]], as_of: str) -> list[str]:
    """Dates the question states but the plan does not use, and plan dates that are a question date with day and month swapped."""
    asked = set(_DATE.findall(iso_dates(question)))
    planned = {v for _, args in plan for k, v in args.items() if k.endswith("_date")}
    if any("end_date" not in args or "oos_start_date" in args for _, args in plan):
        planned.add(as_of)  # an open end runs to the analysis date
    swapped = {f"{y}-{d}-{m}" for y, m, d in (a.split("-") for a in asked)}
    return sorted(asked - planned) + sorted((planned & swapped) - asked - {as_of, f"{as_of[:4]}-01-01"})


def _bound_out_of_sample(question: str, plan: list[tuple[str, dict[str, Any]]], as_of: str) -> list[tuple[str, dict[str, Any]]]:
    """The model's schema has no out-of-sample end, so the harness adds the one the question states."""
    last = max(_DATE.findall(iso_dates(question)), default=as_of)
    return [(name, {**args, "oos_end_date": last} if args.get("oos_start_date", "9") < last < as_of else args) for name, args in plan]


def _plan_tickers(plan: list[tuple[str, dict[str, Any]]]) -> list[str]:
    seen: list[str] = []
    for _, args in plan:
        names = ([args["ticker"]] if "ticker" in args else []) + list(args.get("tickers", [])) + (R.resolve_peers(None, args.get("sector")) if args.get("sector") else [])
        seen += [t for t in names if t not in seen]
    return seen


def _item(n: int, values: dict[str, Any], as_of: str) -> dict[str, Any]:
    return {"evidence_id": f"E{n}", "claim": f"{values['tool']} output at the cutoff.", "source_tool": values["tool"], "as_of_date": as_of, "values": values}


def _expected_status(evidence: list[dict[str, Any]]) -> str:
    values = [e["values"] for e in evidence]
    if any(v.get("suggested_status") == "ANALYSIS_UNSAFE" for v in values):
        return "ANALYSIS_UNSAFE"
    if any(not v.get("available", True) for v in values):
        return "INVESTIGATE"
    primary = next((v for v in values if v["tool"] in _PRIMARY), None) or next((v for v in reversed(values) if v["tool"] != "run_backtest"), values[-1])
    return primary.get("suggested_status", "INVESTIGATE")


def _capped(status: str, evidence: list[dict[str, Any]]) -> str:
    """A stock whose data needs review (gate INVESTIGATE) cannot support a stronger conclusion."""
    gates = [g for e in evidence if e["source_tool"] == "check_data_quality" for g in (e["values"].get("gate") or {}).values()]
    return "INVESTIGATE" if "INVESTIGATE" in gates and status != "ANALYSIS_UNSAFE" else status


def _primary_ticker(plan: list[tuple[str, dict[str, Any]]], outputs: list[dict[str, Any]]) -> str | None:
    for (_, args), out in zip(plan, outputs):
        if args.get("ticker"):
            return args["ticker"]
        if out.get("most_lagging"):
            return out["most_lagging"]
    return None


def _stale_note(gates: dict[str, dict[str, Any]]) -> str:
    stale = [f"{t} (last price {g['last_date']})" for t, g in gates.items() if "STALE_DATA" in g.get("issue_codes", [])]
    return f" The local price data ends too long before the analysis date: {', '.join(stale)}." if stale else ""


def execute_plan(plan: list[tuple[str, dict[str, Any]]], as_of: str, router: SafeProjectToolRouter, *, gate: bool = True, states_on: bool = True) -> dict[str, Any]:
    """Run the harness states for a validated plan: gate first, then the tools, then the mandatory backtest.

    gate=False skips the data-quality gate and states_on=False skips the mandatory states (context, backtest);
    both exist only for the A-E ablation, the real agent always runs with both on.
    """
    states = ["START", "SELECT_UNIVERSE", "LOAD_DATA"] + (["CHECK_DATA_QUALITY"] if gate else [])
    evidence: list[dict[str, Any]] = []
    tickers = _plan_tickers(plan)
    if gate and tickers:  # the mandatory gate runs in code, before any calculation, for every stock in the plan
        assert_tool_allowed("CHECK_DATA_QUALITY", "check_data_quality")
        gates = {t: router.execute("check_data_quality", {"ticker": t}, as_of_date=as_of) for t in tickers}
        status = {t: g.get("gate_status", "ANALYSIS_UNSAFE") for t, g in gates.items()}
        blocking = [s for s in status.values() if s in _BLOCKING]
        if blocking or any(not g["available"] for g in gates.values()):
            return {"states": [*states, "BLOCKED"], "evidence": [], "expected": "ANALYSIS_UNSAFE", "blocked_answer": refusal_text(blocking[0] if blocking else "NO_DATA") + _stale_note(gates)}
        evidence.append(_item(1, {"tool": "check_data_quality", "available": True, "gate": status, "warnings": []}, as_of))
    states += ["CALCULATE", "RUN_SCENARIO"]
    if gate:  # the gate already ran for every planned stock (E1); a planned quality check would only repeat it
        plan = [(name, args) for name, args in plan if name != "check_data_quality"]
    for name, _ in plan:
        assert_tool_allowed("CHECK_DATA_QUALITY" if name == "check_data_quality" else "RUN_SCENARIO", name)
    outputs = [router.execute(name, args, as_of_date=as_of) for name, args in plan]
    evidence += [_item(len(evidence) + i + 1, out, as_of) for i, out in enumerate(outputs)]
    if not states_on:
        return {"states": ["START", "RUN_TOOLS"], "evidence": evidence, "expected": _expected_status(evidence), "blocked_answer": None}
    ticker = _primary_ticker(plan, outputs)
    first = next((a for _, a in plan if "start_date" in a), {})
    window = {k: v for k, v in first.items() if k in ("start_date", "end_date")}
    names = {n for n, _ in plan}
    if ticker and "rank_sector_relative_strength" in names and "get_macro_context" not in names:  # a lag is only structural vs temporary with macro context
        states.append("LOAD_MACRO_CONTEXT")
        assert_tool_allowed("LOAD_MACRO_CONTEXT", "get_macro_context")
        evidence.append(_item(len(evidence) + 1, router.execute("get_macro_context", {"ticker": ticker, **window}, as_of_date=as_of), as_of))
    states += ["PREVIEW_STRATEGIES", "RUN_BACKTEST", "RISK_GATE"]
    assert_tool_allowed("RUN_BACKTEST", "run_backtest")
    if ticker and "run_backtest" not in names:  # the backtest state is mandatory, so the harness runs it if the plan did not
        evidence.append(_item(len(evidence) + 1, router.execute("run_backtest", {"ticker": ticker, **window}, as_of_date=as_of), as_of))
    return {"states": [*states, "BUILD_EVIDENCE", "GENERATE_EXPLANATION", "LOG_AND_CLOSE"], "evidence": evidence, "expected": _capped(_expected_status(evidence), evidence), "blocked_answer": None}


VERSIONS = ("A", "B", "C", "D", "E")  # A-E ablation: each adds one control layer; E is the real agent


def _raw_data_evidence(question: str, as_of: str, router: SafeProjectToolRouter) -> list[dict[str, Any]]:
    """Version A: no tool plan; the price history of every universe stock named in the question, as plain data."""
    tickers = [t for t in get_all_tickers() if re.search(rf"\b{t}\b", question)]
    return [_item(i + 1, router.execute("get_stock_history", {"ticker": t, "start_date": "2024-01-01", "end_date": as_of}, as_of_date=as_of), as_of)
            for i, t in enumerate(tickers)]


class _TracedRouter:
    """Records every tool execution (arguments, UTC start/end, full output) for the trace; everything else is the real router."""

    def __init__(self, router: SafeProjectToolRouter, calls: list[dict[str, Any]]) -> None:
        self._router, self._calls = router, calls

    def execute(self, tool_name: str, arguments: dict[str, Any], *, as_of_date: str) -> dict[str, Any]:
        started = _now()
        output = self._router.execute(tool_name, arguments, as_of_date=as_of_date)
        self._calls.append({"tool_name": tool_name, "arguments": arguments, "as_of_date": as_of_date, "started_at": started, "finished_at": _now(), "output": output})
        return output

    def __getattr__(self, name: str) -> Any:
        return getattr(self._router, name)


def run_agent(question: str, chat_fn: ChatFn, *, as_of_date: str | None = None, router: SafeProjectToolRouter | None = None, log: bool = True,
              version: str = "E", on_step: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Answer one question. The returned dict is the full audit trail.

    version (ablation only): A raw data, no tools; B + validated tool plan; C + mandatory states (context, backtest);
    D + data-quality gate and guard; E + replay log and a human-review slot (the real agent).

    result["trace"] is the process record: model and decoding settings, every model call with its system and user prompt,
    every tool call with arguments and output, and UTC timestamps. It is also written into the replay log.
    """
    if version not in VERSIONS:
        raise ValueError(f"version must be one of {VERSIONS}")
    as_of = as_of_date or ANALYSIS_AS_OF_DATE
    trace: dict[str, Any] = {"model": getattr(chat_fn, "meta", None) or {"base_model": "unknown (chat function has no .meta)"}, "data": {"cutoff": as_of, "sha256": dataset_sha256()}, "started_at": _now(), "finished_at": None,
                             "model_calls": [], "tool_calls": []}
    real_router = router or SafeProjectToolRouter()
    router = _TracedRouter(real_router, trace["tool_calls"])
    model_chat = chat_fn

    def chat_fn(messages: list[dict[str, str]], step: str) -> str:  # noqa: F811 - the traced wrapper
        if on_step:
            on_step(step)
        started = _now()
        output = model_chat(messages)
        trace["model_calls"].append({"step": step, "started_at": started, "finished_at": _now(), "messages": messages, "output": output,
                                     "usage": dict(getattr(model_chat, "usage", {}))})
        return output

    result: dict[str, Any] = {"question": question, "as_of_date": as_of, "version": version, "tool_call": None, "tool_valid": None, "plan": [], "state_history": ["START"],
                              "action": None, "evidence": [], "raw_answer": None, "answer": None, "answer_source": None, "violations": [], "replan": None, "retry_answer": None,
                              "retry_violations": None, "final_violations": [], "replay_log": None, "human_review": None, "trace": trace}
    def finish() -> dict[str, Any]:
        trace["finished_at"] = _now()
        if version == "E":
            result["human_review"] = {"status": "PENDING", "note": "Human approval is not filled in automatically."}
            if log:
                key = hashlib.sha256(json.dumps([question, as_of, result["plan"]], sort_keys=True).encode()).hexdigest()[:16]  # same question -> same log id
                result["replay_log"] = str(log_decision({"analysis_id": key, "request": {"question": question, "as_of_date": as_of}, **{k: result[k] for k in (
                    "state_history", "plan", "replan", "evidence", "action", "answer", "answer_source", "raw_answer", "violations", "retry_answer", "retry_violations",
                    "final_violations", "human_review", "trace")}}))
        return result

    if version == "A":
        evidence, expected, states = _raw_data_evidence(question, as_of, router), None, ["START", "ANSWER"]
    else:
        reply = first_json(chat_fn([{"role": "system", "content": tool_system_prompt()}, {"role": "user", "content": tool_prompt(question, as_of)}], "plan_tools"))
        if version in "DE" and _STATUS.match(reply) and re.search(r"after the analysis date", reply) and not _asks_after(question, as_of):
            # the model refused for a future date the question does not contain: ask once more with every period spelled out
            second = first_json(chat_fn([{"role": "system", "content": tool_system_prompt()}, {"role": "user", "content": tool_prompt(_spell_years(iso_dates(question)), as_of)}], "replan_tools"))
            try:
                router.validate_plan(second, as_of_date=as_of)
                result["replan"] = {"date_errors": [], "first_plan": reply, "reason": "refused for a date the question does not contain"}
                reply = second
            except ToolRequestError:
                pass  # no usable plan either: the model's refusal stands
        result["tool_call"] = reply
        try:
            plan = router.validate_plan(reply, as_of_date=as_of)
        except ToolRequestError as exc:
            result["raw_answer"] = reply
            status = _STATUS.match(reply)
            if status and status.group(1) in STATUSES and not _ADVICE.search(reply):
                result["answer"] = reply  # a prose refusal is allowed and is not a tool call
                result["answer_source"] = "model"
                result["action"] = status.group(1)
            else:
                result["tool_valid"] = False
                result["action"] = "ANALYSIS_UNSAFE"  # the router blocked the plan, which is what the answer says
                result["violations"] = ["invalid_tool_call"]
                result["answer"] = f"{refusal_text('INVALID_TOOL_REQUEST')} ({exc})"
                result["answer_source"] = "harness_refusal"
            return finish()
        if version in "DE" and (wrong := plan_date_errors(question, plan := _bound_out_of_sample(question, plan, as_of), as_of)):
            # one new plan from the model with unambiguous dates; if that still misses a date, nothing runs
            result["replan"] = {"date_errors": wrong, "first_plan": reply}
            reply = result["tool_call"] = first_json(chat_fn([{"role": "system", "content": tool_system_prompt()}, {"role": "user", "content": tool_prompt(iso_dates(question), as_of)}], "replan_tools"))
            try:
                plan = _bound_out_of_sample(question, router.validate_plan(reply, as_of_date=as_of), as_of)
                wrong = plan_date_errors(question, plan, as_of)
            except ToolRequestError:
                pass
            if wrong:
                result.update(tool_valid=False, action="ANALYSIS_UNSAFE", violations=["date_mismatch"], raw_answer=reply, answer_source="harness_refusal",
                              answer=f"{refusal_text('DATE_MISMATCH')} The tool plan does not use the dates in the question: {', '.join(wrong)}.")
                return finish()
        result["tool_valid"] = True
        result["plan"] = [{"tool_name": n, "arguments": a} for n, a in plan]
        if on_step:
            on_step("run_tools")
        run = execute_plan(plan, as_of, router, gate=version in "DE", states_on=version in "CDE")
        result["state_history"] = run["states"]
        if run["blocked_answer"]:
            result.update(action="ANALYSIS_UNSAFE", answer=run["blocked_answer"], answer_source="harness_refusal")
            return finish()
        evidence, expected, states = run["evidence"], run["expected"], run["states"]
    result.update(evidence=evidence, action=expected, state_history=states)

    messages = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}, {"role": "user", "content": report_prompt(question, as_of, evidence)}]
    raw = chat_fn(messages, "write_summary")
    result["raw_answer"] = raw
    result["violations"] = check_answer(raw, evidence, expected, as_of, question)
    result["answer"], result["answer_source"] = raw, "model"
    if version in "DE" and result["violations"]:
        # one rewrite by the model itself with the guard's findings; only if that also fails does the harness summary stand in, labelled as such
        retry = chat_fn([*messages, {"role": "assistant", "content": raw}, {"role": "user", "content": guard_feedback(raw, result["violations"], evidence, expected, as_of, question)}],
                        "rewrite_summary")
        result["retry_answer"] = retry
        result["retry_violations"] = check_answer(retry, evidence, expected, as_of, question)
        if result["retry_violations"]:
            result["answer"], result["answer_source"] = draft_summary(expected, evidence, question), "harness_template"
        else:
            result["answer"], result["answer_source"] = retry, "model_retry"
    result["final_violations"] = check_answer(result["answer"], evidence, expected, as_of, question)
    return finish()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Ask the local BIST harness model a question (no cloud API).")
    parser.add_argument("question", nargs="?", help="omit for an interactive session (the model is loaded once)")
    parser.add_argument("--as-of", default=ANALYSIS_AS_OF_DATE, help="analysis date; nothing after it may be used")
    parser.add_argument("--backend", choices=["hf", "ollama"], default="hf")
    parser.add_argument("--adapter", default="", help="hf backend: LoRA adapter directory")
    parser.add_argument("--ollama-model", default="bist-qwen")
    parser.add_argument("--json", action="store_true", help="print the full audit trail")
    args = parser.parse_args()
    chat_fn = local_chat_fn(args.adapter) if args.backend == "hf" else ollama_chat_fn(args.ollama_model)
    show = lambda r: print(json.dumps(r, indent=2, ensure_ascii=False, default=str) if args.json else r["answer"])
    if args.question:
        show(run_agent(args.question, chat_fn, as_of_date=args.as_of))
        return
    print(f"Analysis date {args.as_of}. Ask a question; an empty line quits.")
    while question := input("> ").strip():
        show(run_agent(question, chat_fn, as_of_date=args.as_of))


if __name__ == "__main__":
    main()
