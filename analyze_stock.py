import json
import os
import re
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


def find_stock(query: str) -> tuple[str, str, str, str]:
    """한국(KRX) 및 미국(S&P500/NASDAQ) 상장종목 통합 검색 -> (code, name, market, currency)"""
    q = query.strip()

    # 1. 영문 티커 또는 영문 종목명인 경우 -> 미국 시장 우선 검색
    if re.fullmatch(r"[A-Za-z0-9.\-]{1,10}", q) and not q.isdigit():
        ticker = q.upper()
        for mkt_code, mkt_label in [("S&P500", "US-SP500"), ("NASDAQ", "US-NASDAQ")]:
            try:
                us_df = fdr.StockListing(mkt_code)
                sym_col = "Symbol" if "Symbol" in us_df.columns else "Code"
                us_df[sym_col] = us_df[sym_col].astype(str).str.upper()
                exact = us_df[us_df[sym_col] == ticker]
                if not exact.empty:
                    r = exact.iloc[0]
                    return str(r[sym_col]), str(r["Name"]), mkt_label, "USD"
            except Exception:
                continue
        # 목록에 없어도 직접 티커 조회 시도
        return ticker, ticker, "US", "USD"

    # 2. 영문 포함 긴 이름(예: Apple, NVIDIA) -> 미국 종목명 검색
    if re.search(r"[A-Za-z]", q):
        for mkt_code, mkt_label in [("S&P500", "US-SP500"), ("NASDAQ", "US-NASDAQ")]:
            try:
                us_df = fdr.StockListing(mkt_code)
                sym_col = "Symbol" if "Symbol" in us_df.columns else "Code"
                partial = us_df[us_df["Name"].astype(str).str.contains(q, case=False, na=False)]
                if not partial.empty:
                    r = partial.iloc[0]
                    return str(r[sym_col]).upper(), str(r["Name"]), mkt_label, "USD"
            except Exception:
                continue

    # 3. 한국 KRX 검색 (6자리 코드 또는 한글 종목명)
    krx = fdr.StockListing("KRX")
    krx = krx[krx["Market"].isin(["KOSPI", "KOSDAQ"])].copy()
    krx["Code"] = krx["Code"].astype(str).str.zfill(6)
    krx["Name"] = krx["Name"].astype(str)

    if q.isdigit() and len(q) <= 6:
        code6 = q.zfill(6)
        exact = krx[krx["Code"] == code6]
        if not exact.empty:
            r = exact.iloc[0]
            return r["Code"], r["Name"], r["Market"], "KRW"

    exact_name = krx[krx["Name"] == q]
    if not exact_name.empty:
        r = exact_name.iloc[0]
        return r["Code"], r["Name"], r["Market"], "KRW"

    partial = krx[krx["Name"].str.contains(q, case=False, na=False)]
    if not partial.empty:
        r = partial.iloc[0]
        return r["Code"], r["Name"], r["Market"], "KRW"

    raise ValueError(f"종목을 찾을 수 없습니다: {query}")


def evaluate_five_masters(df: pd.DataFrame) -> tuple[dict, dict]:
    """5대 투자 대가 정량 점수 + 점수 산출 근거/코멘트 생성"""
    close = float(df["Close"].iloc[-1])
    ma5 = float(df["MA5"].iloc[-1])
    ma20 = float(df["MA20"].iloc[-1])
    ma60 = float(df["MA60"].iloc[-1])
    ma120 = float(df["MA120"].iloc[-1])
    vol_ratio = float(df["Volume"].iloc[-1] / max(df["VOL_MA5"].iloc[-1], 1))
    ret_20d = ((close - float(df["Close"].iloc[-20])) / float(df["Close"].iloc[-20])) * 100
    high_60d = float(df["High"].tail(60).max())
    low_60d = float(df["Low"].tail(60).min())
    pos_60d = (close - low_60d) / max(high_60d - low_60d, 1e-6)
    dist_ma20 = ((close - ma20) / ma20) * 100

    # 1. 워렌 버핏 (장기 추세 안정성)
    above_120 = close > ma120
    ma60_up = ma60 > float(df["MA60"].iloc[-10])
    buffett_raw = 65 + (15 if above_120 else 0) + (10 if ma60_up else 0) + min(10, int(vol_ratio * 3))
    buffett = min(99, max(50, int(buffett_raw)))
    buffett_reason = (
        f"120일 장기선 {'상회(우상향)' if above_120 else '하회(약세)'}, "
        f"60일 추세선 {'상승 유지' if ma60_up else '둔화'} · 장기 보유 안정성 {'양호' if above_120 and ma60_up else '점검 필요'}."
    )

    # 2. 피터 린치 (중기 실적/가격 탄력)
    sweet_growth = 5 <= ret_20d <= 28
    mid_golden = ma20 > ma60
    lynch_raw = 62 + (15 if sweet_growth else 5) + (13 if mid_golden else 0) + (10 if vol_ratio >= 1.3 else 0)
    lynch = min(99, max(50, int(lynch_raw)))
    lynch_reason = (
        f"최근 20일 수익률 {ret_20d:+.1f}%({'적정 성장 탄력 구간' if sweet_growth else '단기 과열 또는 정체'}), "
        f"20일·60일선 {'정배열' if mid_golden else '역배열'}."
    )

    # 3. 벤저민 그레이엄 (안전마진 및 과열 배제)
    safe_band = 0.25 <= pos_60d <= 0.72
    not_overheated = close <= ma20 * 1.05
    graham_raw = 65 + (20 if safe_band else 5) + (15 if not_overheated else 0)
    graham = min(99, max(50, int(graham_raw)))
    graham_reason = (
        f"60일 고저점 대비 현재 위치 {int(pos_60d * 100)}%({'안전마진 박스권' if safe_band else '고점 추격 또는 바닥 이탈'}), "
        f"20일선 이격도 {dist_ma20:+.1f}%({'적정' if not_overheated else '단기 과열'})."
    )

    # 4. 앙드레 코스톨라니 (수급 전환 및 심리)
    rebound_20 = close > ma20 and float(df["Close"].iloc[-2]) <= float(df["MA20"].iloc[-2]) * 1.01
    kostolany_raw = 60 + (18 if rebound_20 else 8) + min(22, int(vol_ratio * 8))
    kostolany = min(99, max(50, int(kostolany_raw)))
    kostolany_reason = (
        f"5일 평균 대비 거래량 {vol_ratio:.2f}배 유입, "
        f"{'20일선 안착 초입의 수급 전환 포착' if rebound_20 else '기존 추세 내 수급 강도 반영'}."
    )

    # 5. 제시 리버모어 (추세 돌파 모멘텀)
    aligned_short = close > ma5 > ma20
    breakout_vol = vol_ratio >= 1.8
    livermore_raw = 58 + (18 if aligned_short else 5) + (14 if breakout_vol else (7 if vol_ratio >= 1.2 else 0)) + (10 if pos_60d >= 0.65 else 0)
    livermore = min(99, max(50, int(livermore_raw)))
    livermore_reason = (
        f"단기 정배열(종가>5일>20일) {'충족' if aligned_short else '미충족'}, "
        f"거래량 {vol_ratio:.2f}배({'강한 돌파 신호' if breakout_vol else '돌파 에너지 대기'})."
    )

    scores = {
        "buffett": buffett,
        "lynch": lynch,
        "graham": graham,
        "kostolany": kostolany,
        "livermore": livermore,
    }
    scores["avg"] = round(sum(scores.values()) / 5, 1)

    reasons = {
        "buffett": buffett_reason,
        "lynch": lynch_reason,
        "graham": graham_reason,
        "kostolany": kostolany_reason,
        "livermore": livermore_reason,
    }
    return scores, reasons


def make_comment(item: dict) -> str:
    unit = "$" if item["currency"] == "USD" else "원"
    p_str = f"${item['price']:,.2f}" if item["currency"] == "USD" else f"{int(item['price']):,}원"
    st_str = f"${item['swing_target']:,.2f}" if item["currency"] == "USD" else f"{int(item['swing_target']):,}원"
    ss_str = f"${item['swing_stop']:,.2f}" if item["currency"] == "USD" else f"{int(item['swing_stop']):,}원"

    fallback = (
        f"현재가 {p_str}({item['chg_pct']:+.2f}%, 거래량 {item['vol_ratio']}배). "
        f"5대 대가 평균 {item['scores']['avg']}점 · 단기 목표 {st_str} / 손절 {ss_str} 대응."
    )
    if not GEMINI_API_KEY or genai is None:
        return fallback
    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        prompt = (
            f"종목 {item['name']}({item['code']}, {item['market']}, 통화:{unit})의 현재가는 {p_str}({item['chg_pct']:+.2f}%), "
            f"거래량 배수 {item['vol_ratio']}배, 5대 대가 평균 {item['scores']['avg']}점입니다. "
            f"점수 근거: 버핏({item['scores']['buffett']}점)-{item['master_reasons']['buffett']} / "
            f"리버모어({item['scores']['livermore']}점)-{item['master_reasons']['livermore']}. "
            "5대 대가 관점을 종합한 핵심 매매 코멘트를 한국어 2문장(100자 이내)으로 작성하세요."
        )
        resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        if resp and resp.text and resp.text.strip():
            return resp.text.strip()
    except Exception:
        pass
    return fallback


def round_price(val: float, currency: str):
    if currency == "USD":
        return round(val, 2)
    return int(round(val, -1))


def analyze_one(query: str) -> dict:
    code, name, mkt, currency = find_stock(query)
    start_dt = (NOW - timedelta(days=210)).strftime("%Y-%m-%d")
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
    close = round_price(float(last["Close"]), currency)
    chg_pct = round(((float(last["Close"]) - float(prev["Close"])) / float(prev["Close"])) * 100, 2)
    vol_ratio = round(float(last["Volume"]) / max(float(last["VOL_MA5"]), 1), 2)
    scores, master_reasons = evaluate_five_masters(df)

    recent_bars = [
        {
            "date": idx.strftime("%Y-%m-%d"),
            "open": round_price(float(r["Open"]), currency),
            "high": round_price(float(r["High"]), currency),
            "low": round_price(float(r["Low"]), currency),
            "close": round_price(float(r["Close"]), currency),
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
        "currency": currency,
        "price": close,
        "chg_pct": chg_pct,
        "vol_ratio": vol_ratio,
        "ma20": round_price(float(last["MA20"]), currency) if pd.notna(last["MA20"]) else close,
        "ma60": round_price(float(last["MA60"]), currency) if pd.notna(last["MA60"]) else close,
        "scores": scores,
        "master_reasons": master_reasons,
        "swing_target": round_price(float(last["Close"]) * 1.14, currency),
        "swing_stop": round_price(float(last["Close"]) * 0.935, currency),
        "mid_target": round_price(float(last["Close"]) * 1.16, currency),
        "mid_stop": round_price(float(last["Close"]) * 0.925, currency),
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
    print(f"분석 완료: {result['name']}({result['code']}) - {result['price']} {result['currency']}")


if __name__ == "__main__":
    main()
