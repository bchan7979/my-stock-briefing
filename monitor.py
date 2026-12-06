import json
import os
from datetime import datetime, timedelta, timezone
import FinanceDataReader as fdr
import requests

KST = timezone(timedelta(hours=9))
NOW = datetime.now(KST)
TODAY_STR = NOW.strftime("%Y-%m-%d")

WATCHLIST_FILE = "watchlist.json"
TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()


def send_telegram(msg: str):
    if not TG_TOKEN or not TG_CHAT_ID:
        print("[알림 스킵] TELEGRAM_BOT_TOKEN 또는 TELEGRAM_CHAT_ID 미설정:", msg)
        return
    url = f"[https://api.telegram.org/bot](https://api.telegram.org/bot){TELEGRAM_BOT_TOKEN}/sendMessage"
    try:
        requests.post(url, json={"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=10)
    except Exception as e:
        print("텔레그램 발송 실패:", e)


def main():
    if not os.path.exists(WATCHLIST_FILE):
        return

    with open(WATCHLIST_FILE, "r", encoding="utf-8") as f:
        watchlist = json.load(f)

    updated = False
    start_dt = (NOW - timedelta(days=7)).strftime("%Y-%m-%d")

    for item in watchlist:
        code = str(item["code"]).zfill(6)
        name = item["name"]
        entry_p = float(item["entry_price"])
        stop_p = float(item["stop_price"])
        target_p = float(item["target_price"])

        try:
            df = fdr.DataReader(code, start_dt, TODAY_STR)
            if df.empty:
                continue
            last = df.iloc[-1]
            cur_price = float(last["Close"])
            low_price = float(last["Low"])
            high_price = float(last["High"])
            ret_pct = ((cur_price - entry_p) / entry_p) * 100

            # 1. 손절가 도달 체크
            if not item.get("alerted_stop", False) and (cur_price <= stop_p or low_price <= stop_p):
                msg = (
                    f"🚨 <b>[손절가 도달 알림] {name} ({code})</b>\n"
                    f"• 매수가: {int(entry_p):,}원 → 현재가: <b>{int(cur_price):,}원</b> ({ret_pct:+.2f}%)\n"
                    f"• 설정 손절가: {int(stop_p):,}원\n"
                    f"• 대응: 원칙에 따른 리스크 관리(손절) 검토"
                )
                send_telegram(msg)
                item["alerted_stop"] = True
                updated = True

            # 2. 목표 익절가 도달 체크
            if not item.get("alerted_target", False) and (cur_price >= target_p or high_price >= target_p):
                msg = (
                    f"🎯 <b>[목표가 도달 알림] {name} ({code})</b>\n"
                    f"• 매수가: {int(entry_p):,}원 → 현재가: <b>{int(cur_price):,}원</b> ({ret_pct:+.2f}%)\n"
                    f"• 설정 목표가: {int(target_p):,}원\n"
                    f"• 대응: 분할 익절 또는 트레일링 스탑 검토"
                )
                send_telegram(msg)
                item["alerted_target"] = True
                updated = True

        except Exception as e:
            print(f"{name}({code}) 조회 오류:", e)

    if updated:
        with open(WATCHLIST_FILE, "w", encoding="utf-8") as f:
            json.dump(watchlist, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
