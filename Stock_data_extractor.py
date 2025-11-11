import math
from pathlib import Path
from datetime import timedelta

import numpy as np
import pandas as pd

# ---------- CONFIG ----------
XLSX_PATH = Path(r"C:\Users\malik\Downloads\Paper trading info .xlsx")
OUT_RESULTS = Path("insider_returns_results.csv")
OUT_CHART = Path("insider_returns_chart.png")
# ---------------------------

def _make_unique(names):
    seen = {}
    out = []
    for n in map(str, names):
        if n not in seen:
            seen[n] = 0
            out.append(n)
        else:
            seen[n] += 1
            out.append(f"{n}.{seen[n]}")
    return out

def _find_header_row(df, max_rows=8):
    for i in range(min(max_rows, len(df))):
        row = df.iloc[i].astype(str).str.strip().tolist()
        if "Ticker" in row and "Transaction" in row:
            return i
    return 0

def load_all_sheets_with_firstrow_header(xlsx_path: Path) -> pd.DataFrame:
    xl = pd.ExcelFile(xlsx_path)  # if engine error, use engine="openpyxl"
    frames = []
    for sheet in xl.sheet_names:
        tmp = xl.parse(sheet, header=None)
        if tmp.empty:
            continue
        hdr_idx = _find_header_row(tmp, max_rows=8)
        headers = tmp.iloc[hdr_idx].astype(str).str.strip().tolist()
        headers = _make_unique(headers)
        df = tmp.iloc[hdr_idx + 1:].copy()
        df.columns = headers
        df["__SheetName__"] = sheet
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    big = pd.concat(frames, ignore_index=True, sort=False)
    big.columns = _make_unique(big.columns)
    return big

def _to_float(s):
    return (s.astype(str)
             .str.replace(r"[\$,]", "", regex=True)
             .str.replace(r"\s+", "", regex=True)
             .str.extract(r"([-+]?\d*\.?\d+)", expand=False)
             .astype(float))

def _smart_date(x):
    if pd.isna(x): return pd.NaT
    x = str(x).strip()
    for f in ["%b %d '%y", "%b %d %Y", "%Y-%m-%d", "%m/%d/%Y", "%d %b %Y"]:
        try:
            return pd.to_datetime(x, format=f, errors="raise")
        except Exception:
            pass
    return pd.to_datetime(x, errors="coerce")

def pick(colnames, candidates):
    cols = {c.lower(): c for c in colnames}
    for cand in candidates:
        if cand in colnames: return cand
        if cand.lower() in cols: return cols[cand.lower()]
    return None

def next_market_close_price(ticker: str, target_date: pd.Timestamp):
    import yfinance as yf  # import here so script still runs without yfinance until this point
    start = (pd.Timestamp(target_date) - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    end   = (pd.Timestamp(target_date) + pd.Timedelta(days=20)).strftime("%Y-%m-%d")
    hist = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True, threads=False)
    if hist is None or hist.empty:
        return np.nan, pd.NaT
    hist = hist.reset_index()
    hist['Date'] = pd.to_datetime(hist['Date']).dt.tz_localize(None)
    mask = hist['Date'] >= pd.Timestamp(target_date).tz_localize(None)
    if not mask.any():
        return np.nan, pd.NaT
    row = hist.loc[mask].iloc[0]
    return float(row['Close']), row['Date']

def pct_change(buy_price, future_price):
    if pd.isna(buy_price) or buy_price == 0 or pd.isna(future_price):
        return np.nan
    return (future_price - buy_price) / buy_price * 100.0

def main():
    raw = load_all_sheets_with_firstrow_header(XLSX_PATH)
    if raw.empty:
        print("No data loaded from the workbook.")
        return

    raw.columns = [str(c).strip().replace("\n"," ").replace("\r"," ") for c in raw.columns]
    col_ticker = pick(raw.columns, ["Ticker"])
    col_trans  = pick(raw.columns, ["Transaction"])
    col_cost   = pick(raw.columns, ["Cost", "Price", "Avg Cost"])
    col_shares = pick(raw.columns, ["#Shares", "Shares", "Qty"])
    col_value  = pick(raw.columns, ["Value ($)", "Value$", "Value"])
    col_date   = pick(raw.columns, ["Date", "Transaction Date"])

    df = raw.copy()
    if col_value: df[col_value] = _to_float(df[col_value].fillna(""))
    if col_cost:  df[col_cost]  = _to_float(df[col_cost].fillna(""))
    if col_shares:
        df[col_shares] = (df[col_shares].astype(str)
                            .str.replace(r"[,\s]", "", regex=True)
                            .str.extract(r"([-+]?\d+)", expand=False)
                            .astype(float))
    if col_date: df["__BuyDate__"] = df[col_date].apply(_smart_date)

    qual = df.copy()
    if col_trans: qual = qual[qual[col_trans].astype(str).str.strip().str.lower() == "buy"]
    if col_value: qual = qual[qual[col_value] >= 100000]
    qual = qual.dropna(subset=[c for c in [col_ticker, "__BuyDate__", col_cost] if c])

    qual = qual.rename(columns={
        col_ticker: "Ticker",
        col_cost: "BuyPrice",
        col_value: "BuyDollars",
        col_shares: "Shares",
    })
    keep = [c for c in ["Ticker","BuyPrice","BuyDollars","Shares","__BuyDate__","__SheetName__"] if c in qual.columns]
    qual = qual[keep].reset_index(drop=True)

    if qual.empty:
        print("No qualifying rows (Buy & >= $100,000).")
        return

    # Fetch prices and compute returns
    horizons = [("+1D", pd.Timedelta(days=1)),
                ("+1W", pd.Timedelta(days=7)),
                ("+1M", pd.Timedelta(days=30))]

    results = []
    for _, row in qual.iterrows():
        ticker = str(row["Ticker"]).strip().upper()
        buy_dt = row["__BuyDate__"]
        buy_px = row["BuyPrice"]
        entry = {
            "Ticker": ticker,
            "BuyDate": buy_dt,
            "BuyPrice": buy_px,
            "BuyDollars": row.get("BuyDollars", np.nan),
            "Shares": row.get("Shares", np.nan),
            "__SheetName__": row.get("__SheetName__", ""),
        }
        for label, delta in horizons:
            target = buy_dt + delta
            price, actual_dt = next_market_close_price(ticker, target)
            entry[f"Price {label}"] = price
            entry[f"Date {label}"] = actual_dt
            entry[f"% Change {label}"] = pct_change(buy_px, price)
        results.append(entry)

    out = pd.DataFrame(results)
    out.to_csv(OUT_RESULTS, index=False)
    print(f"Saved: {OUT_RESULTS.resolve()}")

    # Chart
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["% Change +1D","% Change +1W","% Change +1M"]
    summary = out.groupby("Ticker")[cols].mean().sort_values("% Change +1M", ascending=False)

    ax = summary.plot(kind="bar", figsize=(12,6))
    ax.set_title("Average % Change After +1D, +1W, +1M (Qualifying $100k+ Buys)")
    ax.set_xlabel("Ticker")
    ax.set_ylabel("Percent Change")
    ax.legend(title="Horizon")
    plt.tight_layout()
    plt.savefig(OUT_CHART, dpi=150)
    print(f"Saved: {OUT_CHART.resolve()}")

if __name__ == "__main__":
    main()
