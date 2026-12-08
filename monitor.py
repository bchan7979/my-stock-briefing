import json
import os
import re
from datetime import datetime, timedelta, timezone
import FinanceDataReader as fdr
import requests

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
WATCHLIST_FILE = "watchlist.json"
KST = timezone(timedelta(hours=9))


def send_telegram(message: str) -> bool:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[알림 스킵] TELEGRAM_BOT_TOKEN 또는 TELEGRAM_CHAT_ID 미설정")
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
    }
    try:
        res = requests.post(url, json=payload, timeout=15)
        res.raise_for_status()
        print("[텔레그램 발송 성공]")
        return True
    except Exception as e:
        print(f"텔레그램 발송 실패: {e}")
        return False


def is_us_stock(code: str, currency: str | None = None) -> bool:
    if currency and str(currency).upper() == "USD":
        return True
    return bool(re.search(r"[A-Za-z]", str(code).strip()))


def get_kr_current_price(code: str) -> int:
    url = "https://polling.finance.naver.com/api/realtime/domestic/stock/" + code
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        res = requests.get(url, headers=headers, timeout=10)
        res.raise_for_status()
        data = res.json()
        datas = data.get("datas") or []
        if datas and "closePrice" in datas[0]:
            raw = str(datas[0]["closePrice"]).replace(",", "").strip()
            return int(float(raw))
    except Exception:
        pass

    try:
        url2 = f"https://m.stock.naver.com/api/stock/{code}/basic"
        res2 = requests.get(url2, headers=headers, timeout=10)
        res2.raise_for_status()
        data2 = res2.json()
        raw2 = str(data2.get("closePrice", "")).replace(",", "").strip()
        if raw2:
            return int(float(raw2))
    except Exception as e:
        raise RuntimeError(f"국내 현재가 조회 실패: {e}")

    raise RuntimeError("국내 현재가 데이터를 찾지 못함")


def get_us_current_price(ticker: str) -> float:
    now_kst = datetime.now(KST)
    start_dt = (now_kst - timedelta(days=10)).strftime("%Y-%m-%d")
    end_dt = (now_kst + timedelta(days=1)).strftime("%Y-%m-%d")
    df = fdr.DataReader(ticker.upper(), start_dt, end_dt)
    if df is None or df.empty:
        raise RuntimeError(f"미국 주가 데이터 없음: {ticker}")
    return round(float(df["Close"].iloc[-1]), 2)


def fmt_price(val: float, us: bool) -> str:
    if us:
        return f"${float(val):,.2f}"
    return f"{int(round(float(val))):,}원"


def main():
    if not os.path.exists(WATCHLIST_FILE):
        print("watchlist.json 파일이 없습니다.")
        return

    with open(WATCHLIST_FILE, "r", encoding="utf-8") as f:
        raw_watch = json.load(f)

    watchlist = raw_watch if isinstance(raw_watch, list) else raw_watch.get("items", [])
    if not watchlist:
        print("감시할 종목이 없습니다.")
        return

    updated = False

    for item in watchlist:
        code = str(item.get("code", "")).strip()
        name = str(item.get("name", "")).strip()
        stop_price = item.get("stop_price")
        target_price = item.get("target_price")
        alerted_stop = bool(item.get("alerted_stop", False))
        alerted_target = bool(item.get("alerted_target", False))
        us = is_us_stock(code, item.get("currency"))

        if not code:
            continue

        try:
            price = get_us_current_price(code) if us else get_kr_current_price(code)
            print(
                f"{name}({code}) 현재가: {fmt_price(price, us)} | "
                f"손절가: {stop_price} | 목표가: {target_price}"
            )

            if (
                target_price is not None
                and float(target_price) > 0
                and not alerted_target
                and price >= float(target_price)
            ):
                msg = (
                    f"🎯 [목표가 도달 알림] {name} ({code})\n"
                    f"현재가: {fmt_price(price, us)}\n"
                    f"목표가: {fmt_price(float(target_price), us)}"
                )
                if send_telegram(msg):
                    item["alerted_target"] = True
                    updated = True

            if (
                stop_price is not None
                and float(stop_price) > 0
                and not alerted_stop
                and price <= float(stop_price)
            ):
                msg = (
                    f"🛑 [손절가 도달 알림] {name} ({code})\n"
                    f"현재가: {fmt_price(price, us)}\n"
                    f"손절가: {fmt_price(float(stop_price), us)}"
                )
                if send_telegram(msg):
                    item["alerted_stop"] = True
                    updated = True

        except Exception as e:
            print(f"{name}({code}) 조회 오류: {e}")

    if updated:
        payload_out = watchlist if isinstance(raw_watch, list) else {**raw_watch, "items": watchlist}
        with open(WATCHLIST_FILE, "w", encoding="utf-8") as f:
            json.dump(payload_out, f, ensure_ascii=False, indent=2)
        print("watchlist.json 알림 상태 업데이트 완료")


if __name__ == "__main__":
    main()
