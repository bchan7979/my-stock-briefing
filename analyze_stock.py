import json
import os
from datetime import datetime, timedelta, timezone
import FinanceDataReader as fdr
import pandas as pd

try:
    from google import genai
except ImportError:
    genai = None

KST = timezone(timedelta(hours=9))
NOW = datetime.now(KST)
TODAY_STR = NOW.strftime("%Y-%m-%d")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
STOCK_QUERY = os.environ.get("STOCK_QUERY", "").strip()
CUSTOM_FILE = "custom_analysis.json"


def load_json(path: str, default):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default
    return default


def save_json(path: str, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def find_stock(query: str) -> tuple[str, str, str]:
    krx = fdr.StockListing("KRX")
    krx = krx[krx["Market"].isin(["KOSPI", "KOSDAQ"])].copy()
    krx["Code"] = krx["Code"].astype(str).str.zfill(6)
    krx["Name"] = krx["Name"].astype(str)

    q = query.strip()
    if q.isdigit() and len(q) <= 6:
        code6 = q.zfill(6)
        exact = krx[krx["Code"] == code6]
        if not exact.empty:
            r = exact.iloc[0]
            return r["Code"], r["Name"], r["Market"]

    exact_name = krx[krx["Name"] == q]
    if not exact_name.empty:
        r = exact_name.iloc[0]
        return r["Code"], r["Name"], r["Market"]

    partial = krx[krx["Name"].str.contains(q, case=False, na=False)]
    if not partial.empty:
        r = partial.iloc[0]
        return r["Code"], r["Name"], r["Market"]

    raise ValueError(f"종목을 찾을 수 없습니다: {query}")


def score_five_masters(df: pd.DataFrame) -> dict:
    close = float(df["Close"].iloc[-1])
    ma20 = float(df["MA20"].iloc[-1])
    ma60 = float(df["MA60"].iloc[-1])
    ma120 = float(df["MA120"].iloc[-1])
    vol_ratio = float(df["Volume"].iloc[-1] / max(df["VOL_MA5"].iloc[-1], 1))
    ret_20d = ((close - float(df["Close"].iloc[-20])) / float(df["Close"].iloc[-20])) * 100
    high_60d = float(df["High"].tail(60).max())
    low_60d = float(df["Low"].tail(60).min())
    pos_60d = (close - low_60d) / max(high_60d - low_60d, 1)

    buffett = 65 + (15 if close > ma120 else 0) + (10 if ma60 > float(df["MA60"].iloc[-10]) else 0) + min(10, int(vol_ratio * 3))
    lynch = 62 + (15 if 5 <= ret_20d <= 28 else 5) + (13 if ma20 > ma60 else 0) + (10 if vol_ratio >= 1.3 else 0)
    graham = 65 + (20 if 0.25 <= pos_60d <= 0.72 else 5) + (15 if close <= ma20 * 1.05 else 0)
    kostolany = 60 + (18 if close > ma20 and float(df["Close"].iloc[-2]) <= float(df["MA20"].iloc[-2]) * 1.01 else 8) + min(22, int(vol_ratio * 8))
    livermore = 58 + (18 if close > float(df["MA5"].iloc[-1]) > ma20 else 5) + (14 if vol_ratio >= 1.8 else (7 if vol_ratio >= 1.2 else 0)) + (10 if pos_60d >= 0.65 else 0)

    scores = {
        "buffett": min(99, max(50, int(buffett))),
        "lynch": min(99, max(50, int(lynch))),
        "graham": min(99, max(50, int(graham))),
        "kostolany": min(99, max(50, int(kostolany))),
        "livermore": min(99, max(50, int(livermore))),
    }
    scores["avg"] = round(sum(scores.values()) / 5, 1)
    return scores


def make_comment(item: dict) -> str:
    fallback = (
        f"현재가 {item['price']:,}원(등락 {item['chg_pct']:+.2f}%, 거래량 {item['vol_ratio']}배). "
        f"단기 목표 {item['swing_target']:,}원/손절 {item['swing_stop']:,}원, 중기 목표 {item['mid_target']:,}원/손절 {item['mid_stop']:,}원 기준 대응."
    )
    if not GEMINI_API_KEY or genai is None:
        return fallback
    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        prompt = (
            f"종목 {item['name']}({item['code']}, {item['market']})의 현재가는 {item['price']:,}원({item['chg_pct']:+.2f}%), "
            f"거래량 배수 {item['vol_ratio']}배, 5대 대가 평균 {item['scores']['avg']}점입니다. "
            "버핏·린치·그레이엄·코스톨라니·리버모어 관점의 실전 매매 의견을 한국어 2문장(90자 이내)으로 요약하세요."
        )
        resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        if resp and resp.text and resp.text.strip():
            return resp.text.strip()
    except Exception:
        pass
    return fallback


def analyze_one(query: str) -> dict:
    code, name, mkt = find_stock(query)
    start_dt = (NOW - timedelta(days=200)).strftime("%Y-%m-%d")
    df = fdr.DataReader(code, start_dt, TODAY_STR)
    if df.empty or len(df) < 25:
        raise RuntimeError(f"{name}({code}) 시세 데이터를 불러올 수 없습니다.")

    df["MA5"] = df["Close"].rolling(5).mean()
    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA60"] = df["Close"].rolling(60).mean()
    df["MA120"] = df["Close"].rolling(120).mean()
    df["VOL_MA5"] = df["Volume"].rolling(5).mean()

    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else last
    close = int(last["Close"])
    chg_pct = round(((close - float(prev["Close"])) / float(prev["Close"])) * 100, 2)
    vol_ratio = round(float(last["Volume"]) / max(float(last["VOL_MA5"]), 1), 2)
    scores = score_five_masters(df)

    recent_bars = [
        {
            "date": idx.strftime("%Y-%m-%d"),
            "open": int(r["Open"]),
            "high": int(r["High"]),
            "low": int(r["Low"]),
            "close": int(r["Close"]),
            "volume": int(r["Volume"]),
        }
        for idx, r in df.tail(20).iterrows()
    ]

    item = {
        "analyzed_at": NOW.strftime("%Y-%m-%d %H:%M KST"),
        "query": query,
        "code": code,
        "name": name,
        "market": mkt,
        "price": close,
        "chg_pct": chg_pct,
        "vol_ratio": vol_ratio,
        "ma20": int(last["MA20"]) if pd.notna(last["MA20"]) else close,
        "ma60": int(last["MA60"]) if pd.notna(last["MA60"]) else close,
        "scores": scores,
        "swing_target": int(round(close * 1.14, -1)),
        "swing_stop": int(round(close * 0.935, -1)),
        "mid_target": int(round(close * 1.16, -1)),
        "mid_stop": int(round(close * 0.925, -1)),
        "recent_bars": recent_bars,
    }
    item["comment"] = make_comment(item)
    return item


def main():
    if not STOCK_QUERY:
        raise ValueError("STOCK_QUERY 환경변수가 비어 있습니다.")

    result = analyze_one(STOCK_QUERY)
    existing = load_json(CUSTOM_FILE, {"latest": None, "history": []})
    hist = [x for x in existing.get("history", []) if x.get("code") != result["code"]]
    hist.insert(0, result)

    payload = {
        "updated_at": NOW.strftime("%Y-%m-%d %H:%M KST"),
        "latest": result,
        "history": hist[:10],
    }
    save_json(CUSTOM_FILE, payload)
    print(f"분석 완료: {result['name']}({result['code']}) - {result['price']:,}원")


if __name__ == "__main__":
    main()
