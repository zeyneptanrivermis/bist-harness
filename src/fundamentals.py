"""
Point-in-Time Fundamental Data Module
CSE-481 Engineering Economics Project

Handles quarterly financial statement metrics (Revenue, EBITDA, Net Income, Net Debt, ROE)
aligned with official KAP publication dates to prevent look-ahead bias. Numbers are the ones first published on KAP.
"""

import json
from typing import Dict, List, Optional
from pathlib import Path
import pandas as pd
import numpy as np

from src.config import DATA_DIR

FUNDAMENTALS_DIR = DATA_DIR / "fundamentals"
FUNDAMENTALS_DIR.mkdir(parents=True, exist_ok=True)

# Read from the original KAP filings by scripts/fetch_fundamentals.py; every record carries its KAP disclosure index.
RECORDS_PATH = Path(__file__).with_name("fundamental_records.json")
CURATED_FUNDAMENTAL_RECORDS: List[Dict] = json.loads(RECORDS_PATH.read_text(encoding="utf-8"))["records"]


def init_curated_fundamentals() -> pd.DataFrame:
    """Initializes and saves the curated fundamentals dataset."""
    df = pd.DataFrame(CURATED_FUNDAMENTAL_RECORDS)
    df["kap_disclosure_date"] = pd.to_datetime(df["kap_disclosure_date"])
    df.to_parquet(FUNDAMENTALS_DIR / "bist_quarterly_fundamentals.parquet")
    df.to_csv(FUNDAMENTALS_DIR / "bist_quarterly_fundamentals.csv", index=False)
    return df


def get_fundamental_metrics(ticker: str) -> pd.DataFrame:
    """
    Syllabus Section 32 function:
    Loads point-in-time financial statements and indicators for a given ticker.
    """
    df = pd.DataFrame(CURATED_FUNDAMENTAL_RECORDS)  # never the cached parquet: it may hold older records
    df["kap_disclosure_date"] = pd.to_datetime(df["kap_disclosure_date"])

    ticker_df = df[df["ticker"] == ticker].copy()
    if ticker_df.empty:
        raise ValueError(f"No fundamental records found for ticker {ticker}.")

    ticker_df = ticker_df.sort_values(by="kap_disclosure_date").reset_index(drop=True)
    return add_derived_metrics(ticker_df, ticker)


# Spec section 9 metrics that need balance-sheet, cash-flow or price data. They are NaN until
# real values (e.g. from Fintables) are added as columns; they are never invented here.
EXTERNAL_METRIC_COLUMNS = (
    "roa", "debt_equity", "current_ratio", "quick_ratio", "pe", "pb", "ev_ebitda", "operating_cash_flow",
)
FINANCIAL_SECTORS = ("Banking", "Insurance", "Brokerage")


def add_derived_metrics(frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Add margins, leverage and cash conversion from the stored columns; keep external metrics explicit."""
    df = frame.copy()
    for col in EXTERNAL_METRIC_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    df["net_margin"] = df["net_income"] / df["revenue"]
    # Net debt / trailing-four-quarter EBITDA (NaN until four quarters exist).
    df["net_debt_ebitda"] = df["net_debt"] / df["ebitda"].rolling(4).sum()
    df["cash_conversion"] = df["operating_cash_flow"] / df["net_income"]
    try:
        from src.universe import get_universe_df
        uni = get_universe_df()
        sector = str(uni.loc[uni["ticker"] == ticker, "sector"].iloc[0]) if (uni["ticker"] == ticker).any() else ""
    except Exception:  # universe lookup must never break a metrics read
        sector = ""
    if any(tag in sector for tag in FINANCIAL_SECTORS):
        # Net debt/EBITDA and EBITDA margin are not meaningful for banks, insurers and brokers.
        df[["net_debt_ebitda", "ebitda_margin"]] = np.nan
        df["sector_note"] = "Financial company: industrial ratios disabled; use bank-specific metrics."
    return df
