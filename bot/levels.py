"""Επίπεδα stop/στόχου για μια χειροκίνητη θέση (π.χ. ασήμι): μόνο για ενημέρωση, το bot δεν το χρησιμοποιεί.

Από τα ημερήσια κεριά του Yahoo: τελευταία τιμή, μέση ημερήσια κίνηση (ATR 14), στηρίξεις/αντιστάσεις, και πόσο
συχνά στο παρελθόν μια αγορά έφτασε πρώτα στον στόχο ή στο stop για διάφορους συνδυασμούς (σε πολλαπλάσια του ATR).
Αν σε μία μέρα αγγίχτηκαν και τα δύο, μετράει ως stop (συντηρητικά).

Εκτέλεση:  python -m bot.levels   (σύμβολα από LEVELS_SYMBOLS, προεπιλογή χρυσός GC=F και ασήμι SI=F)
Γράφει το reports/levels.md
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .data import daily
from .strategy import _ema

ROOT = Path(__file__).resolve().parent.parent
NAMES = {"SI=F": "Ασήμι (συμβόλαιο Comex)", "GC=F": "Χρυσός (συμβόλαιο Comex)"}
# (συνεδριάσεις, τίτλος, συνδυασμοί stop/στόχου σε ATR· στόχος None = μόνο stop, έξοδος στο τέλος)
PLANS = [(40, "έως 2 μήνες", [(1.5, 3.0), (2.0, 3.0), (2.0, 4.0), (2.5, 4.0), (3.0, 4.5), (3.0, 6.0)]),
         (80, "έως 4 μήνες", [(3.0, 6.0), (4.0, 6.0), (4.0, 8.0), (5.0, 8.0), (5.0, 10.0), (5.0, None)])]


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(), (df["Low"] - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def outcomes(df: pd.DataFrame, a: pd.Series, k_stop: float, k_tp: float | None, entries: pd.Index,
             hold: int = 40) -> dict:
    """Αγορά στο κλείσιμο κάθε μέρας εισόδου· τι ήρθε πρώτο μέσα σε `hold` συνεδριάσεις."""
    hi, lo, cl = df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy()
    pos = {d: i for i, d in enumerate(df.index)}
    tp_n = st_n = r_sum = ret_sum = n = 0
    for d in entries:
        i = pos[d]
        if i + hold >= len(df):
            continue
        px, dist = cl[i], k_stop * a.iloc[i]
        stop, tp = px - dist, (px + k_tp * a.iloc[i] if k_tp else np.inf)
        r = None
        for j in range(i + 1, i + hold + 1):
            if lo[j] <= stop:
                r = -1.0
                st_n += 1
                break
            if hi[j] >= tp:
                r = k_tp / k_stop
                tp_n += 1
                break
        if r is None:
            r = (cl[i + hold] - px) / dist
        r_sum += r
        ret_sum += r * dist / px
        n += 1
    return {"n": n, "tp": tp_n / n if n else 0, "stop": st_n / n if n else 0, "avg_r": r_sum / n if n else 0,
            "avg_ret": ret_sum / n if n else 0}


def main() -> None:
    symbols = [s.strip() for s in os.environ.get("LEVELS_SYMBOLS", "GC=F,SI=F").split(",") if s.strip()]
    out = ["# Επίπεδα για χειροκίνητη θέση", "",
           "Μόνο για ενημέρωση· το bot δεν το χρησιμοποιεί. Οι τιμές είναι του Yahoo (συμβόλαιο Comex): η τιμή της "
           "Capital.com διαφέρει λίγο, γι' αυτό τα επίπεδα δίνονται και σε % από την τιμή αγοράς.", ""]
    for sym in symbols:
        df = daily(sym, start="2014-01-01")
        for col in ("Open", "High", "Low"):                # το Yahoo δίνει καμιά φορά 0 σε νέο κερί: κρατάμε το κλείσιμο
            df[col] = df[col].where(df[col] > 0, df["Close"])
        a = atr(df)
        last, a_now = float(df["Close"].iloc[-1]), float(a.iloc[-1])
        e50, e150 = float(_ema(df["Close"], 50).iloc[-1]), float(_ema(df["Close"], 150).iloc[-1])

        def chg(n: int) -> float:
            return last / float(df["Close"].iloc[-1 - n]) - 1

        out += [f"## {NAMES.get(sym, sym)} · {df.index[-1]:%d/%m/%Y}", "",
                f"- Τελευταίο κλείσιμο: **{last:.2f} $** · μεταβολή 1 μέρα {chg(1):+.1%}, 5 μέρες {chg(5):+.1%}, "
                f"20 μέρες {chg(20):+.1%}",
                f"- Μέση ημερήσια κίνηση (ATR 14): **{a_now:.2f} $ ({a_now / last:.1%})**",
                f"- Χαμηλό 20 ημερών {df['Low'].iloc[-20:].min():.2f} · χαμηλό 60 ημερών {df['Low'].iloc[-60:].min():.2f}"
                f" · υψηλό 60 ημερών {df['High'].iloc[-60:].max():.2f} · υψηλό έτους {df['High'].iloc[-252:].max():.2f}",
                f"- Μέσος 50 ημερών {e50:.2f} ({last / e50 - 1:+.1%}) · μέσος 150 ημερών {e150:.2f} ({last / e150 - 1:+.1%})"]
        out += ["", "**Τελευταίες 10 συνεδριάσεις:**", "", "| Μέρα | Άνοιγμα | Υψηλό | Χαμηλό | Κλείσιμο |", "|---|---|---|---|---|"]
        out += [f"| {d:%a %d/%m} | {r.Open:.2f} | {r.High:.2f} | {r.Low:.2f} | {r.Close:.2f} |"
                for d, r in df.iloc[-10:].iterrows()]
        hist = df.index[150:]
        dip = hist[(df["Close"] / df["High"].rolling(60).max()).loc[hist] <= 0.90]
        for hold, title, combos in PLANS:
            out += ["", f"**Ιστορικά (2014–σήμερα), αγορά στο κλείσιμο, {title}:**", "",
                    "| Stop | Στόχος | Stop σε $ από σήμερα | Στόχος σε $ από σήμερα | Όλες οι μέρες: στόχος πρώτα / stop "
                    "πρώτα / μέσο R / μέσο % | Μετά από πτώση ≥10% από το υψηλό 60 ημερών: στόχος / stop / μέσο R / μέσο % |",
                    "|---|---|---|---|---|---|"]
            for ks, kt in combos:
                al, dp = outcomes(df, a, ks, kt, hist, hold), outcomes(df, a, ks, kt, dip, hold)
                tp_txt = (f"{kt:g}×ATR ({kt * a_now / last:+.1%})", f"{last + kt * a_now:.2f}") if kt else ("χωρίς", "—")
                out.append(f"| {ks:g}×ATR ({-ks * a_now / last:.1%}) | {tp_txt[0]} | {last - ks * a_now:.2f} | {tp_txt[1]} | "
                           f"{al['tp']:.0%} / {al['stop']:.0%} / {al['avg_r']:+.2f} / {al['avg_ret']:+.1%} | "
                           f"{dp['tp']:.0%} / {dp['stop']:.0%} / {dp['avg_r']:+.2f} / {dp['avg_ret']:+.1%} ({dp['n']} μέρες) |")
        out.append("")
    comma = re.compile(r"(\d)\.(\d)")   # ελληνική υποδιαστολή
    text = "\n".join(comma.sub(r"\1,\2", line) if line.startswith(("-", "|")) else line for line in out)
    path = ROOT / "reports"
    path.mkdir(exist_ok=True)
    (path / "levels.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
