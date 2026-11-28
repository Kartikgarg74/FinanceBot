#!/usr/bin/env python3
"""
Send experiment status update to Telegram every 2 hours.

Reads all 5 arm logs, generates a compact report, sends via Telegram bot.

Usage:
    python scripts/telegram_report.py                    # Send now
    python scripts/telegram_report.py --dry-run           # Print without sending

Setup:
    export TELEGRAM_BOT_TOKEN="your_bot_token"
    export TELEGRAM_CHAT_ID="your_chat_id"
"""

import json
import os
import re
import sys
from datetime import datetime, date
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.experiment_config import TIMEFRAME_CONFIG, EXPERIMENT_DIR, get_arm_dirs

# Load from .env if not in environment
_env_path = project_root / ".env"
if _env_path.exists():
    for line in _env_path.read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip())

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")


def get_arm_status(tf: str, today: str) -> dict:
    """Get status for one arm."""
    dirs = get_arm_dirs(tf)
    log = dirs["log"]
    status = {"tf": tf, "alive": False, "capital": 100000, "dd": 0,
              "signals": 0, "trades": 0, "pos": 0, "cycles": 0, "pnl": 0}

    # Check process
    import subprocess
    result = subprocess.run(["pgrep", "-f", f"paper_trade_experiment.py --timeframe {tf}"],
                           capture_output=True, text=True)
    status["alive"] = result.returncode == 0

    if not log.exists():
        return status

    text = log.read_text()
    today_lines = [l for l in text.splitlines() if today in l]

    status["cycles"] = sum(1 for l in today_lines if "Cycle" in l)
    status["signals"] = sum(1 for l in today_lines if "SIGNAL:" in l)
    status["trades"] = sum(1 for l in today_lines if "TRADE:" in l)

    # Latest portfolio
    for line in reversed(text.splitlines()):
        m = re.search(r"capital=(\d+\.?\d*)", line)
        if m:
            status["capital"] = float(m.group(1))
            break
    for line in reversed(text.splitlines()):
        m = re.search(r"dd=(\d+\.?\d*)", line)
        if m:
            status["dd"] = float(m.group(1))
            break
    for line in reversed(text.splitlines()):
        m = re.search(r"pos=(\d+)", line)
        if m:
            status["pos"] = int(m.group(1))
            break

    status["pnl"] = status["capital"] - 100000

    # Feedback/learning stats
    fb_path = dirs["feedback"]
    if fb_path.exists():
        try:
            fb = json.loads(fb_path.read_text())
            status["feedback_trades"] = len(fb)
            if fb:
                status["accuracy"] = sum(1 for f in fb if f.get("correct", False)) / len(fb) * 100
        except Exception:
            pass

    return status


def build_telegram_message() -> str:
    """Build compact Telegram message."""
    today = date.today().isoformat()
    now = datetime.now().strftime("%H:%M")

    lines = [
        f"📊 *FinanceBot Experiment* — {today} {now}",
        "",
        "```",
        f"{'Arm':<6} {'Status':<5} {'Capital':>9} {'P&L':>8} {'DD%':>5} {'Sig':>4} {'Trd':>4}",
        "-" * 48,
    ]

    arms = {}
    for tf in TIMEFRAME_CONFIG:
        s = get_arm_status(tf, today)
        arms[tf] = s
        status_icon = "OK" if s["alive"] else "DEAD"
        lines.append(
            f"{tf:<6} {status_icon:<5} {s['capital']:>9,.0f} {s['pnl']:>+7,.0f} "
            f"{s['dd']:>4.1f} {s['signals']:>4} {s['trades']:>4}"
        )

    lines.append("```")

    # Leader
    leader = max(arms.values(), key=lambda x: x["pnl"])
    lines.append(f"\n🏆 *Leader:* {leader['tf']} ({leader['pnl']:+,.0f})")

    # Alerts
    dead = [tf for tf, s in arms.items() if not s["alive"]]
    high_dd = [tf for tf, s in arms.items() if s["dd"] > 30]
    if dead:
        lines.append(f"\n🚨 *DEAD ARMS:* {', '.join(dead)}")
    if high_dd:
        lines.append(f"\n⚠️ *High drawdown:* {', '.join(high_dd)}")

    # Self-learning
    total_fb = sum(arms[tf].get("feedback_trades", 0) for tf in arms)
    if total_fb > 0:
        lines.append(f"\n🧠 *Self-learning:* {total_fb} trades learned from")

    if not dead and not high_dd:
        lines.append("\n✅ All arms healthy")

    return "\n".join(lines)


def send_telegram(message: str):
    """Send message via Telegram bot."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("ERROR: Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID env vars")
        print("  export TELEGRAM_BOT_TOKEN='your_token'")
        print("  export TELEGRAM_CHAT_ID='your_chat_id'")
        return False

    import requests
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "Markdown",
    }
    try:
        resp = requests.post(url, json=payload, timeout=10)
        if resp.status_code == 200:
            print("Telegram message sent successfully")
            return True
        else:
            print(f"Telegram send failed: {resp.status_code} {resp.text}")
            return False
    except Exception as e:
        print(f"Telegram send error: {e}")
        return False


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Print without sending")
    args = parser.parse_args()

    msg = build_telegram_message()
    print(msg)

    if not args.dry_run:
        send_telegram(msg)


if __name__ == "__main__":
    main()
