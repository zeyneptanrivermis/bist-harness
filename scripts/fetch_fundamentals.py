"""Build src/fundamental_records.json from the original KAP filings (the project itself only reads the JSON, offline).

    python scripts/fetch_fundamentals.py [--cache DIR]      (needs internet)

Every number is read from the financial report as first published on KAP, so nothing is restated later. Second and third
quarters use the three-month columns the company itself reports; the first quarter is the year-to-date column. The fourth
quarter is not reported, so it is year - nine months, the latter carried to December purchasing power with TUIK CPI (TMS 29).
Whether a company applies TMS 29 is not assumed: the same formula must reproduce its reported second and third quarters.
"""
import argparse
import json
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
from lxml import html

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import MACRO_DATA_DIR  # noqa: E402
from src.universe import get_sector_map  # noqa: E402

OUT = ROOT / "src" / "fundamental_records.json"
KAP = "https://www.kap.org.tr/tr/api/disclosure/members/byCriteria"
EXPORT = "https://www.kap.org.tr/tr/api/notification/export/excel/{}"
NO_EBITDA = ("Banking", "Insurance", "Brokerage", "Holding")  # industrial ratios are not meaningful
RULES = {"3 Aylık": 1, "6 Aylık": 2, "9 Aylık": 3, "Yıllık": 4}
FISCAL_SHIFT = {"MAVI": 1}  # fiscal quarters end in April, July, October, January
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
EXPENSES = ("Pazarlama Giderleri", "Genel Yönetim Giderleri", "Araştırma ve Geliştirme Giderleri")


def call(method: str, url: str, **kwargs) -> requests.Response:
    """One polite request: a pause before each, and a long wait when KAP answers 429 (rate limit)."""
    for _ in range(12):
        time.sleep(4)
        response = requests.request(method, url, headers=HEADERS, timeout=120, **kwargs)
        if response.status_code == 429:
            print("KAP rate limit, waiting 5 minutes", flush=True)
            time.sleep(300)
            continue
        response.raise_for_status()
        return response
    raise RuntimeError("KAP keeps answering 429; try again later")


def filings(cache: Path) -> dict:
    """(ticker, year, quarter) -> first 'Finansal Rapor'. The endpoint returns at most 2000 rows, so a full window is split."""
    first, stack = {}, [(date(2024, 4, 15), date.today())]
    while stack:
        a, b = stack.pop()
        path = cache / f"list_{a}_{b}.json"
        if path.exists():
            rows = json.loads(path.read_text(encoding="utf-8"))
        elif (b - a).days > 330:  # the endpoint rejects windows longer than a year
            rows = None
        else:
            rows = call("POST", KAP, json={"fromDate": str(a), "toDate": str(b), "mkkMemberOidList": [], "subjectList": [], "disclosureClass": "FR"}).json()
            if isinstance(rows, list):
                path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        if (not isinstance(rows, list) or len(rows) >= 2000) and a < b:
            mid = a + (b - a) // 2
            stack += [(a, mid), (mid + timedelta(days=1), b)]
            continue
        for r in rows if isinstance(rows, list) else []:
            if r.get("subject") == "Finansal Rapor" and r.get("ruleType") in RULES:
                when = pd.to_datetime(r["publishDate"], dayfirst=True)
                for t in (r.get("stockCodes") or "").split(","):
                    key = (t.strip(), r["year"], RULES[r["ruleType"]])
                    if key not in first or when < first[key][0]:
                        first[key] = (when, r["disclosureIndex"])
    return first


def report(index: int, cache: Path) -> dict:
    """label -> list of the values in its first row with numbers, in million TRY (or the reported currency unit scaled to millions)."""
    path = cache / f"{index}.html"
    if not path.exists():
        path.write_bytes(call("GET", EXPORT.format(index)).content)
    tree = html.fromstring(path.read_bytes().decode("utf-8", "ignore"))
    text = " ".join(tree.itertext())
    unit = re.search(r"Sunum Para Birimi\s*([\d.]*)\s*([A-ZÇĞİÖŞÜ]+)", text)
    scale = (float(unit[1].replace(".", "")) if unit and unit[1] else 1.0) / 1e6
    out: dict = {"_currency": unit[2] if unit else None}
    for tr in tree.iter("tr"):
        cells = [td for td in tr.findall("td") if "taxonomy-context-value" in (td.get("class") or "")]
        if not cells:
            continue
        label = tr.xpath(".//div[contains(@class,'gwt-Label')][1]")
        values = []
        for td in cells:
            raw = "".join(td.itertext()).strip().replace(".", "").replace(",", ".")
            try:
                values.append(float(raw.replace("(", "-").replace(")", "")) * scale)
            except ValueError:
                values.append(None)
        if label and any(v is not None for v in values):
            out.setdefault(re.sub(r"\s+", " ", "".join(label[0].itertext())).strip(), values)
    return out


def flows(r: dict, column: int) -> dict | None:
    get = lambda label: (r.get(label) or [])[column:column + 1] or [None]  # noqa: E731
    revenue, gross, net = get("Hasılat")[0], get("BRÜT KAR (ZARAR)")[0], get("Ana Ortaklık Payları")[0]
    if revenue is None or gross is None:
        return None
    return {"revenue": revenue, "operating": gross + sum(get(e)[0] or 0 for e in EXPENSES), "net_income": net if net is not None else get("DÖNEM KARI (ZARARI)")[0]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", default=str(ROOT / "data" / "kap_cache"))
    parser.add_argument("--tickers", nargs="*", default=["ASELS", "BIMAS", "FROTO", "MAVI", "THYAO", "TUPRS"], help="KAP rate-limits downloads; the cache makes a longer list resumable")
    args = parser.parse_args()
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    cpi = pd.read_csv(MACRO_DATA_DIR / "TUIK_CPI.csv", parse_dates=["date"]).set_index("date")["value"]
    filed, records, skipped = filings(cache), [], {}
    for ticker, sector in get_sector_map().items():
        if ticker not in args.tickers or any(tag in sector for tag in NO_EBITDA):
            continue
        shift = pd.DateOffset(months=FISCAL_SHIFT.get(ticker, 0))
        months = lambda y, q: cpi.get(pd.Timestamp(y, 3 * q, 1) + shift)  # noqa: E731
        ratio = lambda y, q: (months(y, q) / months(y, q - 1)) if months(y, q) and months(y, q - 1) else None  # noqa: E731
        keys = sorted((y, q) for t, y, q in filed if t == ticker and y >= 2024)
        reps = {k: report(filed[(ticker, *k)][1], cache) for k in keys}
        assets = {k: (r.get("TOPLAM VARLIKLAR") or [None])[0] for k, r in reps.items()}
        typical = float(pd.Series([a for a in assets.values() if a]).median())
        for k, r in reps.items():  # a filing whose header states the wrong unit (FROTO 2024Q1: "1.000.000 TL" over values in thousands)
            if assets[k] and assets[k] > 100 * typical:
                reps[k] = {label: [v / 1000 if v is not None else None for v in vs] if isinstance(vs, list) else vs for label, vs in r.items()}
                print(ticker, k, "unit header corrected by 1000", flush=True)
        currency = {r["_currency"] for r in reps.values()}
        ytd, own = {k: flows(r, 0) for k, r in reps.items()}, {k: flows(r, 2) for k, r in reps.items() if k[1] in (2, 3)}
        errors = {}
        for tms29 in (True, False):
            d = [abs((ytd[k]["revenue"] - ytd[(k[0], k[1] - 1)]["revenue"] * (ratio(*k) if tms29 else 1)) / own[k]["revenue"] - 1)
                 for k in own if own[k] and own[k]["revenue"] and ytd[k] and ytd.get((k[0], k[1] - 1)) and ratio(*k)]
            errors[tms29] = float(pd.Series(d).median()) if d else 9.0
        tms29 = errors[True] < errors[False]
        if min(errors.values()) > 0.01 or currency != {"TL"}:
            skipped[ticker] = f"currency {sorted(map(str, currency))}, quarter check error TMS29 {errors[True]:.1%} / none {errors[False]:.1%}"
            print(ticker, "SKIPPED", skipped[ticker], flush=True)
            continue
        count = 0
        for k in keys:
            y, q = k
            r, prev = reps[k], (y, q - 1)
            f = 1.0 if not tms29 else (ratio(y, q) if q > 1 else 1.0)
            dep = lambda rep: (rep.get("Amortisman ve İtfa Gideri İle İlgili Düzeltmeler") or [None])[0]  # noqa: E731
            if ytd[k] is None or dep(r) is None or f is None or q > 1 and (prev not in reps or ytd[prev] is None or dep(reps[prev]) is None):
                continue
            part = lambda total, before: total - before * f  # noqa: E731
            cur = ytd[k] if q == 1 else own[k] if q in (2, 3) and own.get(k) else {n: part(ytd[k][n], ytd[prev][n]) for n in ytd[k] if ytd[k][n] is not None and ytd[prev][n] is not None}
            if cur.get("net_income") is None or cur["revenue"] <= 0:
                continue
            depreciation = dep(r) if q == 1 else part(dep(r), dep(reps[prev]))
            ebitda = cur["operating"] + depreciation
            bal = lambda label: (r.get(label) or [0])[0] or 0  # noqa: E731
            debt = bal("Kısa Vadeli Borçlanmalar") + bal("Uzun Vadeli Borçlanmaların Kısa Vadeli Kısımları") + bal("Uzun Vadeli Borçlanmalar") + bal("Diğer Finansal Yükümlülükler")
            net_debt, equity = debt - bal("Nakit ve Nakit Benzerleri") - bal("Finansal Yatırımlar"), bal("Ana Ortaklığa Ait Özkaynaklar") or bal("TOPLAM ÖZKAYNAKLAR")
            when, index = filed[(ticker, y, q)]
            records.append({"ticker": ticker, "period": f"{y}Q{q}", "kap_disclosure_date": str(when.date()), "kap_published_at": str(when), "kap_index": index,
                            "revenue": round(cur["revenue"], 1), "ebitda": round(ebitda, 1), "net_income": round(cur["net_income"], 1), "net_debt": round(net_debt, 1),
                            "roe": round(4 * cur["net_income"] / equity, 4) if equity > 0 else None, "ebitda_margin": round(ebitda / cur["revenue"], 4),
                            "tms29": tms29, "quarter_basis": "reported" if q < 4 else "year minus nine months"})
            count += 1
        print(ticker, count, "TMS29" if tms29 else "no TMS29", f"check error {min(errors.values()):.2%}", flush=True)
    records.sort(key=lambda r: (r["ticker"], r["period"]))
    OUT.write_text(json.dumps({"retrieved_at": str(date.today()), "source": "KAP financial reports as first published: https://www.kap.org.tr/tr/Bildirim/<kap_index>",
                               "units": "million TRY, purchasing power of the quarter's end (TMS 29 companies) or nominal (others)",
                               "ebitda": "gross profit - marketing - administration - R&D + depreciation and amortisation",
                               "net_debt": "financial borrowings - cash and equivalents - current financial investments", "skipped": skipped, "records": records}, ensure_ascii=False, indent=0), encoding="utf-8")
    print(len(records), "records,", len({r["ticker"] for r in records}), "companies; skipped:", list(skipped))


if __name__ == "__main__":
    main()
