import os
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yfinance as yf
import feedparser
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from google import genai

# 1. Configuration
TICKERS = {
    "SP500": "^GSPC",
    "GOLD": "GC=F",
    "OIL": "CL=F",
    "RATES_10Y": "^TNX",
    "NIFTY": "^NSEI"
}

RSS_FEEDS = [
    "https://feeds.reuters.com/reuters/businessNews",
    "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms"
]

os.makedirs("data", exist_ok=True)
os.makedirs("output", exist_ok=True)
CACHE_PATH = "data/history_cache.parquet"


def fetch_market_data() -> pd.DataFrame:
    """Downloads multi-decade daily closes and caches them to Parquet."""
    print("Fetching historical market data...")
    raw = yf.download(
        list(TICKERS.values()),
        start="1990-01-01",
        progress=False,
        threads=False
    )["Close"]

    # Map Yahoo symbols back to clean names
    inv_map = {v: k for k, v in TICKERS.items()}
    df = raw.rename(columns=inv_map).sort_index()
    df = df.ffill().dropna(subset=["SP500", "GOLD", "OIL", "RATES_10Y"])
    df.to_parquet(CACHE_PATH)
    return df


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Creates scale-invariant multi-asset shape features (returns & ratios)."""
    # Resample to month-end to capture macro regimes cleanly without daily noise
    m = df.resample("ME").last().copy()
    feat = pd.DataFrame(index=m.index)

    for col in ["SP500", "GOLD", "OIL"]:
        feat[f"{col}_ret_3m"] = m[col].pct_change(3)
        feat[f"{col}_ret_12m"] = m[col].pct_change(12)
        feat[f"{col}_ret_36m"] = m[col].pct_change(36)
        feat[f"{col}_ma12_ratio"] = (m[col] / m[col].rolling(12).mean()) - 1.0

    # Rate regime change (absolute % point shift over 12m and 36m)
    feat["RATES_chg_12m"] = m["RATES_10Y"].diff(12)
    feat["RATES_chg_36m"] = m["RATES_10Y"].diff(36)

    # Cross-asset structural ratios (normalized via 5-year rolling z-score)
    gold_oil = np.log(m["GOLD"] / m["OIL"])
    sp_gold = np.log(m["SP500"] / m["GOLD"])
    feat["GOLD_OIL_z"] = (gold_oil - gold_oil.rolling(60).mean()) / gold_oil.rolling(60).std()
    feat["SP_GOLD_z"] = (sp_gold - sp_gold.rolling(60).mean()) / sp_gold.rolling(60).std()

    return feat.dropna()


def compute_forward_outcomes(m_prices: pd.DataFrame, match_date: pd.Timestamp) -> dict:
    """Calculates actual 1Y, 5Y, and 10Y returns following a historical date."""
    outcomes = {}
    idx_loc = m_prices.index.get_loc(match_date)

    for label, months in [("1Y", 12), ("5Y", 60), ("10Y", 120)]:
        target_loc = idx_loc + months
        if target_loc < len(m_prices):
            future_row = m_prices.iloc[target_loc]
            base_row = m_prices.iloc[idx_loc]
            outcomes[label] = {
                "SP500_pct": round(((future_row["SP500"] / base_row["SP500"]) - 1) * 100, 1),
                "GOLD_pct": round(((future_row["GOLD"] / base_row["GOLD"]) - 1) * 100, 1),
                "OIL_pct": round(((future_row["OIL"] / base_row["OIL"]) - 1) * 100, 1),
            }
        else:
            outcomes[label] = "In progress (less than window elapsed)"
    return outcomes


def find_historical_analogs(df: pd.DataFrame, feat: pd.DataFrame, top_k: int = 4) -> list:
    """Finds top non-overlapping historical periods matching today's multi-asset shape."""
    m_prices = df.resample("ME").last().loc[feat.index]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(feat)

    today_vec = scaled[-1].reshape(1, -1)
    # Exclude the most recent 18 months so matches come from distinct past regimes
    hist_matrix = scaled[:-18]
    hist_dates = feat.index[:-18]

    sims = cosine_similarity(today_vec, hist_matrix)[0]
    ranked_indices = np.argsort(sims)[::-1]

    analogs = []
    selected_dates = []

    for idx in ranked_indices:
        candidate_date = hist_dates[idx]
        # Enforce at least 24 months separation between selected analog eras
        if all(abs((candidate_date - d).days) > 730 for d in selected_dates):
            selected_dates.append(candidate_date)
            analogs.append({
                "date": candidate_date.strftime("%Y-%m"),
                "similarity_score": round(float(sims[idx]) * 100, 1),
                "snapshot_at_match": {
                    "SP500_12m_ret": round(float(feat.loc[candidate_date, "SP500_ret_12m"]) * 100, 1),
                    "GOLD_12m_ret": round(float(feat.loc[candidate_date, "GOLD_ret_12m"]) * 100, 1),
                    "OIL_12m_ret": round(float(feat.loc[candidate_date, "OIL_ret_12m"]) * 100, 1),
                    "10Y_Rate_Level": round(float(m_prices.loc[candidate_date, "RATES_10Y"]), 2),
                },
                "subsequent_outcomes": compute_forward_outcomes(m_prices, candidate_date)
            })
        if len(analogs) == top_k:
            break

    return analogs


def fetch_live_headlines(limit_per_feed: int = 5) -> list:
    """Pulls current global & market headlines from free RSS feeds."""
    headlines = []
    for url in RSS_FEEDS:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:limit_per_feed]:
                headlines.append(entry.title)
        except Exception:
            continue
    return headlines[:15]


def generate_llm_synthesis(current_snapshot: dict, analogs: list, headlines: list) -> str:
    """Uses Gemini free tier to synthesize historical analogs with current affairs."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return "GEMINI_API_KEY not set. Skipping narrative synthesis."

    client = genai.Client(api_key=api_key)
    prompt = f"""
You are a quantitative macro historian. Do NOT make deterministic predictions.
Analyze how today's multi-asset market regime compares to the closest statistical historical analogs,
and explain what happened over the following 1, 5, and 10 years in each historical case.

TODAY'S MARKET REGIME ({current_snapshot['as_of']}):
{json.dumps(current_snapshot, indent=2)}

TOP STATISTICAL HISTORICAL ANALOGS (Multi-Asset Cosine Similarity):
{json.dumps(analogs, indent=2)}

TODAY'S LIVE MACRO HEADLINES:
{chr(10).join('- ' + h for h in headlines)}

Provide a structured briefing:
1. **Current Regime Fingerprint**: Summarize what stocks, gold, oil, and rates are doing right now.
2. **Historical Parallels (Why These Eras Match)**: Break down each matched period, what macro/geopolitical events drove that era, and how today's headlines compare.
3. **1-to-10-Year Historical Playbook**: Compare the 1Y, 5Y, and 10Y outcomes across those analogs—highlighting where they converged and where they diverged.
"""
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )
    return response.text


def main():
    df = fetch_market_data()
    feat = build_feature_matrix(df)
    m_prices = df.resample("ME").last().loc[feat.index]
    latest_date = feat.index[-1]

    current_snapshot = {
        "as_of": latest_date.strftime("%Y-%m-%d"),
        "SP500_12m_ret_pct": round(float(feat.iloc[-1]["SP500_ret_12m"]) * 100, 1),
        "GOLD_12m_ret_pct": round(float(feat.iloc[-1]["GOLD_ret_12m"]) * 100, 1),
        "OIL_12m_ret_pct": round(float(feat.iloc[-1]["OIL_ret_12m"]) * 100, 1),
        "10Y_Rate_Level": round(float(m_prices.iloc[-1]["RATES_10Y"]), 2),
        "Nifty_Latest": round(float(df["NIFTY"].dropna().iloc[-1]), 1) if "NIFTY" in df else None
    }

    analogs = find_historical_analogs(df, feat, top_k=4)
    headlines = fetch_live_headlines()
    narrative = generate_llm_synthesis(current_snapshot, analogs, headlines)

    payload = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "current_snapshot": current_snapshot,
        "historical_analogs": analogs,
        "live_headlines": headlines,
        "ai_synthesis": narrative
    }

    with open("output/latest_analysis.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    with open("output/daily_brief.md", "w", encoding="utf-8") as f:
        f.write(f"# Macro Historical Analog Briefing ({current_snapshot['as_of']})\n\n")
        f.write(narrative)

    print("Run completed successfully. Outputs saved to output/latest_analysis.json and output/daily_brief.md")


if __name__ == "__main__":
    main()
