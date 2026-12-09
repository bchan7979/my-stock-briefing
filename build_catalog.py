import json
import os
import FinanceDataReader as fdr

CATALOG_FILE = "stocks_catalog.json"

FALLBACK_STOCKS = [
    {"code": "437730", "name": "삼현", "market": "KOSDAQ"},
    {"code": "080220", "name": "제주반도체", "market": "KOSDAQ"},
    {"code": "005930", "name": "삼성전자", "market": "KOSPI"},
    {"code": "000660", "name": "SK하이닉스", "market": "KOSPI"},
    {"code": "035420", "name": "NAVER", "market": "KOSPI"},
    {"code": "035720", "name": "카카오", "market": "KOSPI"},
    {"code": "005380", "name": "현대차", "market": "KOSPI"},
    {"code": "000270", "name": "기아", "market": "KOSPI"},
    {"code": "011570", "name": "현대위아", "market": "KOSPI"},
    {"code": "018880", "name": "한온시스템", "market": "KOSPI"},
    {"code": "090710", "name": "휴림로봇", "market": "KOSDAQ"},
    {"code": "NVDA", "name": "NVIDIA Corp.", "market": "US-NASDAQ"},
    {"code": "AAPL", "name": "Apple Inc.", "market": "US-NASDAQ"},
    {"code": "MSFT", "name": "Microsoft Corp.", "market": "US-NASDAQ"},
    {"code": "TSLA", "name": "Tesla Inc.", "market": "US-NASDAQ"},
    {"code": "IREN", "name": "IREN Limited", "market": "US-NASDAQ"},
]


def load_existing() -> list[dict]:
    if os.path.exists(CATALOG_FILE):
        try:
            with open(CATALOG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return data
                if isinstance(data, dict) and isinstance(data.get("items"), list):
                    return data["items"]
        except Exception:
            pass
    return []


def collect_stocks() -> list[dict]:
    merged: dict[str, dict] = {}

    def put(code: str, name: str, market: str):
        c = str(code).strip()
        n = str(name).strip()
        m = str(market).strip()
        if not c or not n:
            return
        if m.startswith("US"):
            c = c.upper()
        elif c.isdigit() and len(c) < 6:
            c = c.zfill(6)
        merged[f"{m}:{c}"] = {"code": c, "name": n, "market": m}

    for item in FALLBACK_STOCKS + load_existing():
        put(item.get("code", ""), item.get("name", ""), item.get("market", ""))

    # 1. 한국 KRX (KOSPI / KOSDAQ)
    try:
        krx = fdr.StockListing("KRX")
        if krx is not None and not krx.empty:
            krx = krx[krx["Market"].isin(["KOSPI", "KOSDAQ"])]
            for _, row in krx.iterrows():
                put(str(row.get("Code", "")), str(row.get("Name", "")), str(row.get("Market", "KOSPI")))
    except Exception as e:
        print(f"[경고] KRX 목록 수집 실패: {e}")

    # 2. 미국 S&P500 / NASDAQ
    for mkt_code, mkt_label in [("S&P500", "US-SP500"), ("NASDAQ", "US-NASDAQ")]:
        try:
            us_df = fdr.StockListing(mkt_code)
            if us_df is not None and not us_df.empty:
                sym_col = "Symbol" if "Symbol" in us_df.columns else "Code"
                for _, row in us_df.iterrows():
                    put(str(row.get(sym_col, "")), str(row.get("Name", "")), mkt_label)
        except Exception as e:
            print(f"[경고] {mkt_code} 목록 수집 실패: {e}")

    return list(merged.values())


def main():
    items = collect_stocks()
    with open(CATALOG_FILE, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{CATALOG_FILE} 생성 완료: 총 {len(items)}개 종목")


if __name__ == "__main__":
    main()
