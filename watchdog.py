#!/usr/bin/env python3
"""watchdog.py · Latido del sistema: alerta si auto_scan no corre en >13 h."""
import os
import requests
from datetime import datetime, timezone
from stats_tracker import StatsTracker

MAX_HOURS = 13.0
TELEGRAM_BOT_TOKEN = os.getenv('TELEGRAM_BOT_TOKEN', '')
TELEGRAM_CHAT_ID = os.getenv('TELEGRAM_CHAT_ID', '')


def send(msg):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(msg)
        return
    requests.post(f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
                  json={"chat_id": TELEGRAM_CHAT_ID, "text": msg,
                        "parse_mode": "HTML"}, timeout=10)


def main():
    tr = StatsTracker()
    if not tr.enabled:
        send("🚨 WATCHDOG: Supabase no accesible")
        return 1
    now = datetime.now(timezone.utc)
    problems = []
    try:
        resp = tr.client.table('meta').select('value') \
            .eq('key', 'last_scan_heartbeat').execute()
        if not resp.data:
            problems.append("auto_scan: sin latido registrado")
        else:
            ts = datetime.fromisoformat(resp.data[0]['value'].replace('Z', '+00:00'))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            hours = (now - ts).total_seconds() / 3600
            if hours > MAX_HOURS:
                problems.append(f"auto_scan: último run hace {hours:.1f} h")
    except Exception as e:
        problems.append(f"watchdog: error leyendo meta: {e}")
    if problems:
        send("🚨 <b>WATCHDOG: sistema en silencio</b>\n" +
             "\n".join(f"⚠️ {p}" for p in problems) +
             "\n👉 Revisa Actions → Auto Scan (crash o cron roto).")
        print("PROBLEMAS:", problems)
        return 1
    print("✅ Latido OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
