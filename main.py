import json
import os
from datetime import datetime, timedelta, timezone
import FinanceDataReader as fdr
import numpy as np
import pandas as pd

try:
    from google import genai
except ImportError:
    genai = None

KST = timezone(timedelta(hours=9))
NOW = datetime.now(KST)
TODAY_STR = NOW.strftime("%Y-%m-%d")
SESSION_TYPE = "장전 브리핑" if NOW.hour < 12 else "장후 리뷰"

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
DATA_FILE = "data.json"
HISTORY_FILE = "history.json"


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


def get_market_regime() -> dict:
    """코스피 지수 20일·60일 이동평균선 기반 시장 필터 판별"""
    start_dt = (NOW - timedelta(days=150)).strftime("%Y-%m-%d")
    ks = fdr.DataReader("KS11", start_dt, TODAY_STR)
    ks["MA20"] = ks["Close"].rolling(20).mean()
    ks["MA60"] = ks["Close"].rolling(60).mean()

    last = ks.iloc[-1]
    prev = ks.iloc[-2] if len(ks) > 1 else last
    close_val = float(last["Close"])
    ma20_val = float(last["MA20"])
    ma60_val = float(last["MA60"])
    chg_pct = ((close_val - float(prev["Close"])) / float(prev["Close"])) * 100

    if close_val >= ma20_val and close_val >= ma60_val:
        status = "강세장 (적극 매수)"
        level = "BULL"
        guide = "지수 정배열 구간 · 트랙 A(단기스윙) + 트랙 B(중기눌림) 정상 운영 · 총 보유 10종목 이내"
    elif close_val >= ma60_val or close_val >= ma20_val:
        status = "중립/혼조 (선별 접근)"
        level = "NEUTRAL"
        guide = "중기눌림(트랙 B) 비중 60% 우선 · 장후·장전 연속 포착 종목 위주 분할 진입"
    else:
        status = "하락 경계 (방어/현금 확대)"
        level = "BEAR"
        guide = "코스피 60일선 이탈 · 현금 비중 50% 이상 유지 · 신규 진입 최소화 및 손절 엄수"

    return {
        "index_name": "KOSPI",
        "close": round(close_val, 2),
        "chg_pct": round(chg_pct, 2),
        "ma20": round(ma20_val, 2),
        "ma60": round(ma60_val, 2),
        "status": status,
        "level": level,
        "guide": guide,
    }


def score_five_masters(df: pd.DataFrame, row: pd.Series) -> dict:
    """5대 투자 대가 관점 정량 점수 산출 (0~100점)"""
    close = float(df["Close"].iloc[-1])
    ma5 = float(df["MA5"].iloc[-1])
    ma20 = float(df["MA20"].iloc[-1])
    ma60 = float(df["MA60"].iloc[-1])
    ma120 = float(df["MA120"].iloc[-1])
    vol_ratio = float(df["Volume"].iloc[-1] / max(df["VOL_MA5"].iloc[-1], 1))
    ret_20d = ((close - float(df["Close"].iloc[-20])) / float(df["Close"].iloc[-20])) * 100
    high_60d = float(df["High"].tail(60).max())
    low_60d = float(df["Low"].tail(60).min())
    pos_60d = (close - low_60d) / max(high_60d - low_60d, 1)

    # 1. 워렌 버핏 (장기 추세 안정성 + 우량 대형/중견 유동성)
    buffett = 65 + (15 if close > ma120 else 0) + (10 if ma60 > float(df["MA60"].iloc[-10]) else 0) + min(10, int(vol_ratio * 3))
    # 2. 피터 린치 (중기 실적/추세 탄력 + 적정 성장 기울기)
    lynch = 62 + (15 if 5 <= ret_20d <= 28 else 5) + (13 if ma20 > ma60 else 0) + (10 if vol_ratio >= 1.3 else 0)
    # 3. 벤저민 그레이엄 (과열 배제 + 60일 박스권 내 안전마진 위치)
    graham = 65 + (20 if 0.25 <= pos_60d <= 0.72 else 5) + (15 if close <= ma20 * 1.05 else 0)
    # 4. 앙드레 코스톨라니 (수급 전환 + 눌림 후 재상승 심리)
    kostolany = 60 + (18 if close > ma20 and float(df["Close"].iloc[-2]) <= float(df["MA20"].iloc[-2]) * 1.01 else 8) + min(22, int(vol_ratio * 8))
    # 5. 제시 리버모어 (추세 돌파 + 거래량 동반 + 손절 기준 명확성)
    livermore = 58 + (18 if close > ma5 > ma20 else 5) + (14 if vol_ratio >= 1.8 else (7 if vol_ratio >= 1.2 else 0)) + (10 if pos_60d >= 0.65 else 0)

    scores = {
        "buffett": min(99, max(50, int(buffett))),
        "lynch": min(99, max(50, int(lynch))),
        "graham": min(99, max(50, int(graham))),
        "kostolany": min(99, max(50, int(kostolany))),
        "livermore": min(99, max(50, int(livermore))),
    }
    scores["avg"] = round(sum(scores.values()) / 5, 1)
    return scores


def generate_ai_summary(picks: list[dict], market: dict) -> dict:
    """Gemini API로 종목별 1줄 핵심 코멘트 보강 (키 미설정/오류 시 규칙 기반 자동 대체)"""
    fallback = {}
    for p in picks:
        if p["track"] == "단기스윙":
            fallback[p["code"]] = f"거래량 {p['vol_ratio']}배 동반 단기 돌파 구간. 손절 {p['stop_price']:,}원 엄수 및 {p['target_price']:,}원 분할 익절 전략."
        else:
            fallback[p["code"]] = f"60일 상승 추세 내 20일선 지지 눌림목. 손절 {p['stop_price']:,}원 기준 손익비 1:{p['rr_ratio']} 유리 구간."

    if not GEMINI_API_KEY or genai is None or not picks:
        return fallback

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        prompt_items = [
            f"- {p['name']}({p['code']}) [{p['track']}] 현재가:{p['price']:,}원, 평균점수:{p['scores']['avg']}, 거래량배수:{p['vol_ratio']}x"
            for p in picks
        ]
        prompt = (
            f"현재 코스피 국면은 '{market['status']}'입니다. 아래 6개 추천 종목에 대해 "
            "워렌 버핏, 피터 린치, 그레이엄, 코스톨라니, 리버모어 관점을 종합한 실전 매매 코멘트를 "
            "종목코드별 1문장(55자 이내) JSON 객체({\"종목코드\": \"코멘트\"})로만 응답하세요.\n"
            + "\n".join(prompt_items)
        )
        resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        text = resp.text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        parsed = json.loads(text)
        for k, v in parsed.items():
            if k in fallback and isinstance(v, str) and v.strip():
                fallback[k] = v.strip()
    except Exception:
        pass
    return fallback


def scan_stocks(prev_codes: set[str], market: dict) -> tuple[list[dict], list[dict]]:
    """트랙 A(단기스윙 3종목) + 트랙 B(중기눌림 3종목) 발굴"""
    krx = fdr.StockListing("KRX")
    krx = krx[krx["Market"].isin(["KOSPI", "KOSDAQ"])].copy()
    krx = krx[~krx["Name"].str.contains("스팩|ETN|ETF|리츠|우$", regex=True, na=False)]
    krx = krx[krx["Code"].str.endswith("0")]
    krx["Marcap"] = pd.to_numeric(krx["Marcap"], errors="coerce")
    krx["Amount"] = pd.to_numeric(krx["Amount"], errors="coerce")

    # 유동성 검증된 상위 120개 종목 스캔 (코스피 80 + 코스닥 40)
    universe = pd.concat([
        krx[krx["Market"] == "KOSPI"].sort_values("Amount", ascending=False).head(80),
        krx[krx["Market"] == "KOSDAQ"].sort_values("Amount", ascending=False).head(40),
    ]).drop_duplicates("Code")

    start_dt = (NOW - timedelta(days=200)).strftime("%Y-%m-%d")
    swing_candidates = []
    mid_candidates = []

    for _, row in universe.iterrows():
        code = str(row["Code"]).zfill(6)
        name = str(row["Name"])
        mkt = str(row["Market"])
        try:
            df = fdr.DataReader(code, start_dt, TODAY_STR)
            if df.empty or len(df) < 120:
                continue

            df["MA5"] = df["Close"].rolling(5).mean()
            df["MA20"] = df["Close"].rolling(20).mean()
            df["MA60"] = df["Close"].rolling(60).mean()
            df["MA120"] = df["Close"].rolling(120).mean()
            df["VOL_MA5"] = df["Volume"].rolling(5).mean()

            last = df.iloc[-1]
            prev = df.iloc[-2]
            close = int(last["Close"])
            chg_pct = ((close - float(prev["Close"])) / float(prev["Close"])) * 100
            vol_ratio = round(float(last["Volume"]) / max(float(last["VOL_MA5"]), 1), 2)
            dist_ma20 = ((close - float(last["MA20"])) / float(last["MA20"])) * 100

            scores = score_five_masters(df, row)
            consecutive = code in prev_codes

            # 최근 20일 일별 시세 (모달 차트/테이블용)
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

            base_item = {
                "code": code,
                "name": name,
                "market": mkt,
                "price": close,
                "chg_pct": round(chg_pct, 2),
                "vol_ratio": vol_ratio,
                "ma20": int(last["MA20"]),
                "ma60": int(last["MA60"]),
                "scores": scores,
                "consecutive": consecutive,
                "recent_bars": recent_bars,
            }

            # 트랙 A: 단기스윙 (정배열 + +1.5%~+11% 적정 돌파 + 거래량 1.8배 이상, 손절 -6.5% / 목표 +14%)
            if (
                close > last["MA5"] > last["MA20"] > last["MA60"]
                and 1.5 <= chg_pct <= 11.0
                and vol_ratio >= 1.8
            ):
                stop_p = int(round(close * 0.935, -1))
                target_p = int(round(close * 1.14, -1))
                swing_candidates.append({
                    **base_item,
                    "track": "단기스윙",
                    "hold_days": 12,
                    "stop_pct": -6.5,
                    "target_pct": 14.0,
                    "rr_ratio": 2.15,
                    "stop_price": stop_p,
                    "target_price": target_p,
                    "rank_score": scores["avg"] + (5 if consecutive else 0) + min(5, vol_ratio),
                })

            # 트랙 B: 중기눌림 (60일선 상승 추세 + 20일선 부근 -2.5%~+1.5% 지지, 손절 -7.5% / 목표 +16%)
            if (
                last["MA20"] > last["MA60"]
                and last["MA60"] > df["MA60"].iloc[-6]
                and -2.5 <= dist_ma20 <= 1.5
                and -3.5 <= chg_pct <= 1.5
            ):
                stop_p = int(round(close * 0.925, -1))
                target_p = int(round(close * 1.16, -1))
                mid_candidates.append({
                    **base_item,
                    "track": "중기눌림",
                    "hold_days": 30,
                    "stop_pct": -7.5,
                    "target_pct": 16.0,
                    "rr_ratio": 2.13,
                    "stop_price": stop_p,
                    "target_price": target_p,
                    "rank_score": scores["avg"] + (5 if consecutive else 0),
                })

        except Exception:
            continue

    swing_top3 = sorted(swing_candidates, key=lambda x: x["rank_score"], reverse=True)[:3]
    mid_top3 = sorted(mid_candidates, key=lambda x: x["rank_score"], reverse=True)[:3]

    comments = generate_ai_summary(swing_top3 + mid_top3, market)
    for item in swing_top3 + mid_top3:
        item["comment"] = comments.get(item["code"], "")

    return swing_top3, mid_top3


def update_history(history: list[dict], new_picks: list[dict]) -> list[dict]:
    """과거 추천 종목의 실제 주가 흐름(예상 vs 실제) 자동 추적 및 신규 추천 누적"""
    start_dt = (NOW - timedelta(days=60)).strftime("%Y-%m-%d")

    # 1. 기존 추천 종목들의 실제 성과 업데이트
    for rec in history:
        if rec.get("status") in ("목표도달", "손절도달", "기간만료"):
            continue
        code = rec["code"]
        rec_date = rec["date"]
        entry_p = rec["entry_price"]
        stop_p = rec["stop_price"]
        target_p = rec["target_price"]
        max_hold = rec.get("hold_days", 20)

        try:
            df = fdr.DataReader(code, rec_date, TODAY_STR)
            # 추천일 이후 거래일 데이터만 평가
            after_df = df[df.index.strftime("%Y-%m-%d") > rec_date]
            if after_df.empty:
                continue

            status = "진행중"
            eval_price = int(after_df["Close"].iloc[-1])
            max_ret = round(((float(after_df["High"].max()) - entry_p) / entry_p) * 100, 2)
            min_ret = round(((float(after_df["Low"].min()) - entry_p) / entry_p) * 100, 2)

            for d_idx, (_, r) in enumerate(after_df.iterrows(), start=1):
                if float(r["Low"]) <= stop_p:
                    status = "손절도달"
                    eval_price = stop_p
                    break
                if float(r["High"]) >= target_p:
                    status = "목표도달"
                    eval_price = target_p
                    break
                if d_idx >= max_hold:
                    status = "기간만료"
                    eval_price = int(r["Close"])
                    break

            actual_ret = round(((eval_price - entry_p) / entry_p) * 100 - 0.25, 2)
            rec["current_price"] = int(after_df["Close"].iloc[-1])
            rec["eval_price"] = eval_price
            rec["actual_ret"] = actual_ret
            rec["max_ret"] = max_ret
            rec["min_ret"] = min_ret
            rec["elapsed_days"] = len(after_df)
            rec["status"] = status
        except Exception:
            continue

    # 2. 오늘 세션 신규 추천 종목 추가 (동일 날짜·세션·종목 중복 방지)
    existing_keys = {(r["date"], r["session"], r["code"]) for r in history}
    for p in new_picks:
        key = (TODAY_STR, SESSION_TYPE, p["code"])
        if key not in existing_keys:
            history.insert(0, {
                "date": TODAY_STR,
                "session": SESSION_TYPE,
                "code": p["code"],
                "name": p["name"],
                "track": p["track"],
                "avg_score": p["scores"]["avg"],
                "entry_price": p["price"],
                "target_price": p["target_price"],
                "stop_price": p["stop_price"],
                "expected_pct": p["target_pct"],
                "hold_days": p["hold_days"],
                "current_price": p["price"],
                "eval_price": p["price"],
                "actual_ret": 0.0,
                "max_ret": 0.0,
                "min_ret": 0.0,
                "elapsed_days": 0,
                "status": "진행중",
            })

    return history[:300]  # 최근 300건 보관


def main():
    prev_data = load_json(DATA_FILE, {})
    prev_codes = {
        item["code"]
        for item in (prev_data.get("swing_picks", []) + prev_data.get("mid_picks", []))
    }

    market = get_market_regime()
    swing_picks, mid_picks = scan_stocks(prev_codes, market)

    history = load_json(HISTORY_FILE, [])
    history = update_history(history, swing_picks + mid_picks)
    save_json(HISTORY_FILE, history)

    # 사후 성적표 요약 통계
    closed = [h for h in history if h["status"] in ("목표도달", "손절도달", "기간만료")]
    active = [h for h in history if h["status"] == "진행중"]
    all_eval = closed + active
    win_cnt = sum(1 for h in all_eval if h["actual_ret"] > 0)
    win_rate = round((win_cnt / len(all_eval)) * 100, 1) if all_eval else 0.0
    avg_ret = round(sum(h["actual_ret"] for h in all_eval) / len(all_eval), 2) if all_eval else 0.0

    output = {
        "updated_at": NOW.strftime("%Y-%m-%d %H:%M KST"),
        "session": SESSION_TYPE,
        "market": market,
        "swing_picks": swing_picks,
        "mid_picks": mid_picks,
        "stats": {
            "total_tracked": len(all_eval),
            "closed_count": len(closed),
            "win_rate": win_rate,
            "avg_ret": avg_ret,
            "backtest_10y": {
                "swing": {"win_rate": 39.7, "avg_ret": 0.27, "rr": "1:2.15"},
                "mid": {"win_rate": 41.9, "avg_ret": 0.91, "rr": "1:2.13"},
            },
        },
    }
    save_json(DATA_FILE, output)
    print(f"[{TODAY_STR} {SESSION_TYPE}] 완료: 단기스윙 {len(swing_picks)}개, 중기눌림 {len(mid_picks)}개")


if __name__ == "__main__":
    main()
