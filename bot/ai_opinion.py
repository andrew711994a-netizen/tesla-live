"""«AI γνώμη»: ο Claude κρίνει κάθε σήμα του bot (πάμε / πάμε μικρότερα / όχι) με μια σύντομη αιτιολογία.

ΜΟΝΟ ΚΑΤΑΓΡΑΦΗ: δεν επηρεάζει καμία αγορά. Κάθε πρωί, για κάθε νέο σήμα, η γνώμη γράφεται στο
journal/ai_opinions.csv, ώστε μετά από 30–50 σήματα να φανεί αν τα «όχι» πήγαν πράγματι χειρότερα από τα «πάμε».
Τρέχει μόνο αν υπάρχει το secret ANTHROPIC_API_KEY· αλλιώς δεν κάνει τίποτα.

Το ίδιο κείμενο (κεριά, δείκτες, κατάσταση αγοράς) χρησιμοποιεί και το bot/research_ai.py για το backtest.
Με anonymous=True κρύβει όνομα μετοχής, ημερομηνίες και επίπεδα τιμών, ώστε το μοντέλο να μη «θυμάται» τι έγινε.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .strategy import Params, _ema, signals

MODEL = "claude-opus-5-5"
EFFORT = "medium"
FILE = "ai_opinions.csv"
FIELDS = ["date", "symbol", "kind", "market_ok", "verdict", "p_win", "reason", "model"]
BARS = 60

SYSTEM = """You review trade signals from a fully automated swing-trading bot on large US stocks.

The bot's rules (fixed, you cannot change them):
- Long only. A signal appears at a daily close; the bot buys at the next session's open.
- Signal types: "breakout" (close above the prior 20-day high on volume > 1.2x its 20-day average, in an uptrend)
  or "pullback" (RSI(14) crosses up through 40, in an uptrend). Uptrend = close above EMA150 and EMA50 above EMA150.
- Stop = signal close - 2 x ATR(14). Target = signal close + 3 x ATR(14). Exit after 20 sessions at the latest,
  or at the next open after a close below EMA150.
- Normally the bot only buys while the Nasdaq-100 closes above its own EMA150 (market filter).
- Across many years the average signal has a small positive expectancy; most of the edge comes from a minority of
  trades that reach the target.

Your job: say whether THIS signal looks better or worse than a typical signal of this system, using only the data
given. Answer "go" (take it at normal size), "smaller" (take it at half size) or "no" (skip it). Say "no" or
"smaller" only when you see a concrete reason in the data (for example an extended move far above the averages,
an exhausted breakout, a weak or falling market, a gap or volatility problem, or bad news if news is given),
not out of general caution. Also give p_win: your probability (0 to 1) that the trade ends with a profit.
Always write the reason in Greek (never in English, German or any other language), at most 25 words, plain and concrete."""

SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["go", "smaller", "no"]},
        "p_win": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "p_win", "reason"],
    "additionalProperties": False,
}


def describe(df: pd.DataFrame, market: pd.DataFrame | None, p: Params, symbol: str = "",
             anonymous: bool = False, news: list[str] | None = None) -> str:
    """Κείμενο για το μοντέλο από κεριά έως και τη μέρα του σήματος (τελευταία γραμμή του df)."""
    sg = signals(df, p)
    last = sg.iloc[-1]
    c = df["Close"]
    tail = df.iloc[-BARS:]
    base = float(c.iloc[-1]) if anonymous else 1.0
    scale = 100.0 / base if anonymous else 1.0
    vavg = df["Volume"].rolling(20).mean()

    def px(x: float) -> str:
        return f"{x * scale:.2f}"

    lines = []
    if anonymous:
        lines.append("Stock: undisclosed large US company. Prices are rescaled so the signal-day close = 100; "
                     "dates are hidden (t0 = signal day).")
    else:
        lines.append(f"Stock: {symbol}. Signal day: {df.index[-1]:%Y-%m-%d}.")
    lines.append(f"Signal type: {last['kind']}. Close {px(last['close'])}, EMA50 {px(last['ema_f'])}, "
                 f"EMA{p.ema_slow} {px(last['ema_s'])}, RSI {last['rsi']:.0f}, ATR {px(last['atr'])} "
                 f"({last['atr'] / last['close'] * 100:.1f}% of price). Stop {px(last['stop'])}, target {px(last['tp'])}.")
    hi252 = float(df["High"].iloc[-252:].max())
    r = lambda n: c.iloc[-1] / c.iloc[-1 - n] - 1 if len(c) > n else float("nan")
    lines.append(f"Returns: 5d {r(5):+.1%}, 20d {r(20):+.1%}, 63d {r(63):+.1%}, 252d {r(252):+.1%}. "
                 f"Distance from 52-week high {c.iloc[-1] / hi252 - 1:+.1%}. "
                 f"Distance from EMA50 {last['close'] / last['ema_f'] - 1:+.1%}.")
    if market is not None:
        m = market[market.index <= df.index[-1]]["Close"]
        if len(m) > p.ema_slow:
            me = _ema(m, p.ema_slow)
            m50 = _ema(m, 50)
            lines.append(f"Market (Nasdaq-100): close vs EMA{p.ema_slow} {m.iloc[-1] / me.iloc[-1] - 1:+.1%} "
                         f"(filter {'open' if m.iloc[-1] > me.iloc[-1] else 'CLOSED'}), vs EMA50 "
                         f"{m.iloc[-1] / m50.iloc[-1] - 1:+.1%}, 5d {m.iloc[-1] / m.iloc[-6] - 1:+.1%}, "
                         f"20d {m.iloc[-1] / m.iloc[-21] - 1:+.1%}, EMA{p.ema_slow} 10d slope "
                         f"{me.iloc[-1] / me.iloc[-11] - 1:+.2%}.")
    lines.append(f"\nLast {len(tail)} daily bars (open, high, low, close, volume vs 20-day average):")
    n = len(tail)
    for i, (d, row) in enumerate(tail.iterrows()):
        tag = f"t{i - n + 1}" if anonymous else f"{d:%Y-%m-%d}"
        va = vavg.loc[d]
        vr = f"{row['Volume'] / va:.2f}x" if va and va > 0 and not np.isnan(va) else "-"
        lines.append(f"{tag} {px(row['Open'])} {px(row['High'])} {px(row['Low'])} {px(row['Close'])} {vr}")
    if news:
        lines.append("\nRecent headlines (newest first):")
        lines += [f"- {h}" for h in news[:10]]
    return "\n".join(lines)


def client():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    import anthropic
    return anthropic.Anthropic(max_retries=4)


def ask(cl, text: str) -> dict:
    """Μία κλήση στο μοντέλο. Επιστρέφει {"verdict", "p_win", "reason", "model"} ή σηκώνει σφάλμα."""
    req = dict(model=MODEL, max_tokens=16000, system=SYSTEM,
               output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
               messages=[{"role": "user", "content": text}])
    try:   # αν ο Claude αρνηθεί, ο server ξαναδοκιμάζει σε άλλο μοντέλο
        resp = cl.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **req)
    except Exception as e:
        if type(e).__name__ != "BadRequestError":
            raise
        resp = cl.messages.create(**req)   # χωρίς την εφεδρεία, αν ο λογαριασμός δεν τη δέχεται
    if resp.stop_reason == "refusal":
        raise RuntimeError("το μοντέλο αρνήθηκε")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("η απάντηση κόπηκε")
    out = json.loads(next(b.text for b in resp.content if b.type == "text"))
    out["p_win"] = float(min(1.0, max(0.0, out["p_win"])))
    out["reason"] = " ".join(str(out["reason"]).split())
    out["model"] = resp.model
    return out


def headlines(symbol: str) -> list[str]:
    """Πρόσφατοι τίτλοι ειδήσεων από το Yahoo (μόνο για την καθημερινή καταγραφή· στο backtest δεν υπάρχουν)."""
    try:
        import yfinance as yf
        out = []
        for n in yf.Ticker(symbol).news or []:
            c = n.get("content", n)
            t = c.get("title")
            when = c.get("pubDate") or c.get("providerPublishTime") or ""
            if t:
                out.append(f"{str(when)[:10]} {t}".strip())
        return out[:10]
    except Exception:
        return []


def shadow_log(journal: Path, frames: dict, sigs: dict, market_sym: str, market_is_ok: bool,
               today: pd.Timestamp, p: Params, cl=None) -> str:
    """Γνώμη για κάθε σημερινό σήμα (και όταν το φίλτρο αγοράς είναι κλειστό), στο journal/ai_opinions.csv."""
    cl = cl or client()
    if cl is None:
        return "AI γνώμη: ανενεργή (δεν υπάρχει το ANTHROPIC_API_KEY στα GitHub Secrets)."
    f = journal / FILE
    done = set()
    if f.exists():
        with f.open(encoding="utf-8") as fh:
            done = {(r["date"], r["symbol"]) for r in csv.DictReader(fh)}
    day = str(today.date())
    todo = sorted(s for s, sg in sigs.items() if s != market_sym and bool(sg["long_sig"]) and (day, s) not in done)
    if not todo:
        return "AI γνώμη: κανένα νέο σήμα σήμερα."
    rows, out, errors = [], [], []
    market = frames.get(market_sym)
    for s in todo:
        try:
            g = ask(cl, describe(frames[s], market, p, s, news=headlines(s)))
        except Exception as e:
            errors.append(f"{s} ({type(e).__name__})")
            continue
        rows.append({"date": day, "symbol": s, "kind": sigs[s]["kind"], "market_ok": market_is_ok,
                     "verdict": g["verdict"], "p_win": f"{g['p_win']:.2f}", "reason": g["reason"],
                     "model": g["model"]})
        out.append(f"{s}: {dict(go='πάμε', smaller='μικρότερα', no='όχι')[g['verdict']]} — {g['reason']}")
    if rows:
        journal.mkdir(parents=True, exist_ok=True)
        new = not f.exists()
        with f.open("a", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerows(rows)
    msg = "AI γνώμη (μόνο καταγραφή, δεν αλλάζει τις αγορές): " + (" · ".join(out) or "—")
    if errors:
        msg += f" · ⚠️ χωρίς απάντηση: {', '.join(errors)}"
    return msg
