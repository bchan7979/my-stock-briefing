import json
import os
from datetime import datetime, timedelta, timezone
import FinanceDataReader as fdr
from google import genai
from google.genai import types
import pandas as pd
import yfinance as yf


def screen_all_krx_candidates() -> list[dict]:
    """코스피·코스닥 전 종목을 스캔해 1차 유망 후보 20개를 압축합니다."""
    df = fdr.StockListing("KRX")
    df = df[df["Market"].isin(["KOSPI", "KOSDAQ"])].copy()

    # 스팩 및 우선주(코드 끝자리 0이 아닌 종목) 제외
    df = df[~df["Name"].str.contains("스팩", na=False)]
    df = df[df["Code"].str.endswith("0")]

    for col in ["Close", "ChagesRatio", "Volume", "Amount", "Marcap"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Close", "ChagesRatio", "Amount", "Marcap"])

    # 유동성·안정성 기본 필터: 시총 1,500억 이상 & 일 거래대금 50억 이상
    base = df[(df["Marcap"] >= 150_000_000_000) & (df["Amount"] >= 5_000_000_000)].copy()

    # 트랙 A (모멘텀·수급 주도주): 거래대금 상위권 중 당일 상승세(+0.5% ~ +15%) 종목 10개
    momentum = (
        base[(base["ChagesRatio"] >= 0.5) & (base["ChagesRatio"] <= 15.0)]
        .sort_values(by="Amount", ascending=False)
        .head(10)
    )

    # 트랙 B (우량·가치/역발상): 시총 상위 80위 우량주 중 눌림목(-4.5% ~ +1.5%) 또는 거래대금 상위 10개
    quality = (
        base.sort_values(by="Marcap", ascending=False)
        .head(80)
        .query("-4.5 <= ChagesRatio <= 1.5")
        .sort_values(by="Amount", ascending=False)
        .head(10)
    )

    selected = pd.concat([momentum, quality]).drop_duplicates(subset=["Code"]).head(20)
    return selected.to_dict(orient="records")


def enrich_candidates(candidates: list[dict]) -> list[dict]:
    """선별된 20개 후보의 이동평균선·거래량 배수·재무지표·일자별 시세를 결합합니다."""
    start_date = (datetime.now() - timedelta(days=45)).strftime("%Y-%m-%d")
    enriched = []

    for row in candidates:
        code = str(row["Code"]).zfill(6)
        name = row["Name"]
        market = row["Market"]
        try:
            hist = fdr.DataReader(code, start_date)
            if hist.empty or len(hist) < 5:
                continue

            closes = hist["Close"].dropna()
            volumes = hist["Volume"].dropna()
            latest_close = float(closes.iloc[-1])
            ma5 = round(float(closes.tail(5).mean()), 0)
            ma20 = round(float(closes.tail(20).mean()), 0) if len(closes) >= 20 else ma5
            avg_vol_5d = float(volumes.tail(5).mean())
            vol_ratio = round(float(volumes.iloc[-1]) / avg_vol_5d, 2) if avg_vol_5d > 0 else 1.0

            # 최근 15거래일 일자별 시세 목록 생성
            recent_hist = hist.tail(15)
            daily_rows = []
            prev_c = None
            for idx_dt, r_row in recent_hist.iterrows():
                c_val = float(r_row["Close"])
                v_val = int(r_row["Volume"]) if pd.notna(r_row["Volume"]) else 0
                chg = round(((c_val - prev_c) / prev_c) * 100, 2) if (prev_c and prev_c > 0) else 0.0
                daily_rows.append({
                    "date": idx_dt.strftime("%Y-%m-%d"),
                    "close": round(c_val, 0),
                    "change_pct": chg,
                    "volume": v_val,
                })
                prev_c = c_val

            yf_ticker = f"{code}.KS" if market == "KOSPI" else f"{code}.KQ"
            info = {}
            try:
                info = yf.Ticker(yf_ticker).info or {}
            except Exception:
                info = {}

            enriched.append({
                "ticker": yf_ticker,
                "market": market,
                "name": name,
                "close": round(latest_close, 0),
                "change_pct": round(float(row["ChagesRatio"]), 2),
                "marcap_eok": round(float(row["Marcap"]) / 100_000_000, 0),
                "amount_eok": round(float(row["Amount"]) / 100_000_000, 0),
                "ma5": ma5,
                "ma20": ma20,
                "vol_ratio_vs_5d": vol_ratio,
                "trailing_pe": info.get("trailingPE"),
                "price_to_book": info.get("priceToBook"),
                "return_on_equity": info.get("returnOnEquity"),
                "history": daily_rows,
            })
        except Exception as e:
            print(f"[경고] {name}({code}) 상세 데이터 조회 실패: {e}")

    return enriched


def analyze_with_gemini(snapshots: list[dict], session_label: str) -> list[dict]:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("환경변수 GEMINI_API_KEY가 설정되지 않았습니다.")

    client = genai.Client(api_key=api_key)

    # 토큰 절약을 위해 프롬프트에는 일자별 history 배열을 제외하고 핵심 지표만 전달
    prompt_payload = [{k: v for k, v in item.items() if k != "history"} for item in snapshots]

    prompt = f"""
당신은 코스피·코스닥 전 종목에서 1차 스크리닝된 핵심 후보군을 5명의 전설적인 투자가 관점으로 통합 평가하는 한국 주식 브리핑 엔진입니다.
기준 시점/세션: {session_label}

5대 투자가 평가 기준:
1. buffett (워렌 버핏): 경제적 해자, ROE 등 자본효율성, 장기 복리 관점
2. lynch (피터 린치): 성장성과 이익 모멘텀, 합리적 밸류에이션 관점
3. graham (벤저민 그레이엄): PBR·PER 등 수치 기반 안전마진과 하방 방어
4. kostolany (앙드레 코스톨라니): 유동성(거래대금)·시장 심리와 대중과 반대되는 역발상 시각
5. livermore (제시 리버모어): 5일·20일 이동평균선 추세, 거래량 돌파, 손절·대응 원칙

아래 후보 데이터(코스피/코스닥 혼합) 중 수익 확률과 손익비가 가장 뛰어난 상위 6개 종목을 선별해 반드시 아래 JSON 형식 그대로만 응답하세요. 키 이름을 절대 변경하지 마세요.

{{
  "stocks": [
    {{
      "ticker": "005930.KS",
      "name": "삼성전자 (KOSPI)",
      "close": 58000,
      "change_pct": 1.2,
      "summary": "선별 이유와 현재 차트·수급 핵심 요약 한 줄",
      "scores": {{
        "buffett": {{"score": 82, "comment": "워렌 버핏 관점의 구체적 코멘트"}},
        "lynch": {{"score": 78, "comment": "피터 린치 관점의 구체적 코멘트"}},
        "graham": {{"score": 85, "comment": "벤저민 그레이엄 관점의 구체적 코멘트"}},
        "kostolany": {{"score": 74, "comment": "앙드레 코스톨라니 관점의 구체적 코멘트"}},
        "livermore": {{"score": 76, "comment": "제시 리버모어 관점의 구체적 코멘트"}}
      }},
      "stop_loss": "20일 이동평균선(00,000원) 이탈 시 비중 축소 및 손절 대응"
    }}
  ]
}}

후보 데이터:
{json.dumps(prompt_payload, ensure_ascii=False, indent=2)}
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.3,
        ),
    )
    parsed = json.loads(response.text)
    selected_stocks = parsed.get("stocks", [])

    # 선별된 종목에 원본의 기본정보 및 15거래일 일자별 시세(history)를 병합
    snapshot_map = {item["ticker"]: item for item in snapshots}
    merged_stocks = []
    for st in selected_stocks:
        tkr = st.get("ticker")
        base_item = snapshot_map.get(tkr, {})
        merged = {
            **base_item,
            **st,
            "close": st.get("close") or base_item.get("close"),
            "change_pct": st.get("change_pct") if st.get("change_pct") is not None else base_item.get("change_pct"),
            "history": base_item.get("history", []),
        }
        merged_stocks.append(merged)

    return merged_stocks


def main():
    kst = timezone(timedelta(hours=9))
    now_kst = datetime.now(kst)
    session_label = "장전 브리핑" if now_kst.hour < 12 else "장후 리뷰"

    candidates = screen_all_krx_candidates()
    snapshots = enrich_candidates(candidates)
    if not snapshots:
        raise RuntimeError("수집된 시세 데이터가 없습니다.")

    stocks = analyze_with_gemini(snapshots, session_label)

    output = {
        "updated_at_kst": now_kst.strftime("%Y-%m-%d %H:%M:%S"),
        "session": session_label,
        "disclaimer": "코스피·코스닥 전 종목 1차 필터링 후 5대 투자가 기준으로 선별한 참고용 AI 분석입니다.",
        "recommendations": stocks,
    }

    with open("briefing.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"전 종목 스캔 완료! 최종 {len(stocks)}개 종목 생성")


if __name__ == "__main__":
    main()
