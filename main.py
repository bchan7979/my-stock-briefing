import json
import os
from datetime import datetime, timedelta, timezone
from google import genai
from google.genai import types
import yfinance as yf

# 분석할 국내 대표 후보 종목 (원하시는 종목코드로 수정 가능)
CANDIDATE_TICKERS = {
    "005930.KS": "삼성전자",
    "000660.KS": "SK하이닉스",
    "373220.KS": "LG에너지솔루션",
    "207940.KS": "삼성바이오로직스",
    "005380.KS": "현대차",
    "105560.KS": "KB금융",
    "035420.KS": "NAVER",
    "247540.KQ": "에코프로비엠",
}


def fetch_market_snapshot(tickers: dict) -> list[dict]:
    snapshots = []
    for ticker, name in tickers.items():
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period="1mo")
            if hist.empty or len(hist) < 2:
                continue

            closes = hist["Close"].dropna()
            volumes = hist["Volume"].dropna()
            latest_close = float(closes.iloc[-1])
            prev_close = float(closes.iloc[-2])
            change_pct = round(((latest_close - prev_close) / prev_close) * 100, 2)

            ma5 = round(float(closes.tail(5).mean()), 0) if len(closes) >= 5 else round(latest_close, 0)
            ma20 = round(float(closes.tail(20).mean()), 0) if len(closes) >= 20 else round(latest_close, 0)
            avg_vol_5d = int(volumes.tail(5).mean()) if len(volumes) >= 5 else int(volumes.iloc[-1])
            last_vol = int(volumes.iloc[-1])
            vol_ratio = round(last_vol / avg_vol_5d, 2) if avg_vol_5d > 0 else 1.0

            info = stock.info or {}
            snapshots.append({
                "ticker": ticker,
                "name": name,
                "close": round(latest_close, 0),
                "change_pct": change_pct,
                "ma5": ma5,
                "ma20": ma20,
                "vol_ratio_vs_5d": vol_ratio,
                "trailing_pe": info.get("trailingPE"),
                "price_to_book": info.get("priceToBook"),
                "return_on_equity": info.get("returnOnEquity"),
            })
        except Exception as e:
            print(f"[경고] {name}({ticker}) 조회 실패: {e}")
    return snapshots


def analyze_with_gemini(snapshots: list[dict], session_label: str) -> list[dict]:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("환경변수 GEMINI_API_KEY가 설정되지 않았습니다.")

    client = genai.Client(api_key=api_key)

    prompt = f"""
당신은 5명의 전설적인 투자가 관점을 통합 분석하는 한국 주식 브리핑 엔진입니다.
기준 시점/세션: {session_label}

5대 투자가 평가 기준:
1. buffett (워렌 버핏): 경제적 해자, ROE 등 자본효율성, 장기 복리 관점
2. lynch (피터 린치): 성장성과 이익 모멘텀, 합리적 밸류에이션 관점
3. graham (벤저민 그레이엄): PBR·PER 등 수치 기반 안전마진과 하방 방어
4. kostolany (앙드레 코스톨라니): 유동성·시장 심리와 대중과 반대되는 역발상 시각
5. livermore (제시 리버모어): 이동평균선 추세, 거래량 돌파, 손절·대응 원칙

아래 후보 종목 데이터를 바탕으로 상위 4개 종목을 선별해 반드시 아래 JSON 형식 그대로만 응답하세요. 키 이름을 절대 변경하지 마세요.

{{
  "stocks": [
    {{
      "ticker": "005930.KS",
      "name": "삼성전자",
      "close": 58000,
      "change_pct": 1.2,
      "summary": "종목 핵심 요약 한 줄",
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
{json.dumps(snapshots, ensure_ascii=False, indent=2)}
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
    return parsed.get("stocks", [])


def main():
    kst = timezone(timedelta(hours=9))
    now_kst = datetime.now(kst)
    session_label = "장전 브리핑" if now_kst.hour < 12 else "장후 리뷰"

    snapshots = fetch_market_snapshot(CANDIDATE_TICKERS)
    if not snapshots:
        raise RuntimeError("수집된 시세 데이터가 없습니다.")

    stocks = analyze_with_gemini(snapshots, session_label)

    output = {
        "updated_at_kst": now_kst.strftime("%Y-%m-%d %H:%M:%S"),
        "session": session_label,
        "disclaimer": "본 결과는 참고용 AI 분석이며 투자 판단과 책임은 투자자 본인에게 있습니다.",
        "recommendations": stocks,
    }

    with open("briefing.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print("briefing.json 생성 완료!")


if __name__ == "__main__":
    main()
