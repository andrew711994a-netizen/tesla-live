"""Πόσες μέρες χρειάζεται ιστορικά ο Nasdaq-100 για να ξαναπεράσει πάνω από το φίλτρο του bot (EMA αργός).

Μόνο για ενημέρωση: δεν αλλάζει τίποτα στο bot. Βρίσκει στο παρελθόν μέρες που έμοιαζαν με τη σημερινή
(κλείσιμο κάτω από τον EMA με παρόμοια απόσταση, ύστερα από αρκετές μέρες κάτω από αυτόν) και μετρά
σε πόσες συνεδριάσεις ο δείκτης έκλεισε ξανά πάνω από τον EMA, και αν έμεινε πάνω ή ξαναγύρισε κάτω.
Γράφει reports/filter_wait.md και reports/filter_wait.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import CONFIG
from .data import daily
from .strategy import Params, _ema

BAND = 0.015          # ±1,5 μονάδες γύρω από τη σημερινή απόσταση
MIN_BELOW = 10        # τουλάχιστον τόσες συνεδριάσεις συνεχόμενα κάτω από τον EMA
HORIZONS = [5, 10, 20, 40, 60, 120]
EPISODE_GAP = 20      # δύο ομοιότητες με λιγότερες συνεδριάσεις ανάμεσα μετρούν ως ένα επεισόδιο


def study(close: pd.Series, n: int, today_gap: float | None = None, today_run: int | None = None) -> dict:
    ema = _ema(close, n)
    gap = close / ema - 1
    above = close > ema
    run = (~above).astype(int).groupby(above.cumsum()).cumsum()      # συνεχόμενες μέρες κάτω από τον EMA
    g_now = float(gap.iloc[-1]) if today_gap is None else today_gap
    r_now = int(run.iloc[-1]) if today_run is None else today_run
    g5 = float(gap.iloc[-6]) if len(gap) > 6 else float("nan")

    c = close.values
    ab = above.values
    idx = close.index
    cand = np.where((gap.values >= g_now - BAND) & (gap.values <= g_now + BAND) & (run.values >= MIN_BELOW)
                    & ~np.isnan(ema.values))[0]
    cand = cand[cand < len(c) - 1]
    rows = []
    last = -10**9
    for i in cand:
        first_of_episode = i - last > EPISODE_GAP
        last = i
        nxt = np.where(ab[i + 1:])[0]
        wait = int(nxt[0]) + 1 if len(nxt) else None
        stay = None
        if wait is not None:
            j = i + wait
            after = ab[j:j + 10]
            stay = bool(len(after) == 10 and after.all()) if len(after) == 10 else None
        lo = float(c[i + 1:i + 61].min() / c[i] - 1) if i + 1 < len(c) else float("nan")
        r60 = float(c[min(i + 60, len(c) - 1)] / c[i] - 1)
        rows.append({"date": idx[i].strftime("%Y-%m-%d"), "gap": float(gap.values[i]), "wait": wait,
                     "stayed10": stay, "low60": lo, "ret60": r60, "episode": first_of_episode})
    df = pd.DataFrame(rows)

    def summary(d: pd.DataFrame) -> dict:
        if d.empty:
            return {"n": 0}
        w = d["wait"]
        known = w.dropna()
        out = {"n": int(len(d)),
               "median": float(known.median()) if len(known) else None,
               "within": {h: float((w.fillna(10**9) <= h).mean()) for h in HORIZONS},
               "stayed10": float(d["stayed10"].dropna().mean()) if d["stayed10"].notna().any() else None,
               "low60_median": float(d["low60"].median()),
               "low60_p10": float(d["low60"].quantile(0.10)),
               "ret60_median": float(d["ret60"].median())}
        return out

    return {"asof": idx[-1].strftime("%Y-%m-%d"), "close": float(c[-1]), "ema": float(ema.iloc[-1]),
            "ema_5d_change": float(ema.iloc[-1] / ema.iloc[-6] - 1), "gap": g_now, "gap_5d_ago": g5,
            "days_below": r_now, "need": float(ema.iloc[-1] / c[-1] - 1),
            "all_days": summary(df), "episodes": summary(df[df["episode"]]) if not df.empty else {"n": 0},
            "episode_list": df[df["episode"]].to_dict("records") if not df.empty else []}


def pct(x: float | None, d: int = 0) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:+.{d}f}%".replace(".", ",")


def num(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


def share(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.0f}%"


def report(r: dict, n: int) -> str:
    a, e = r["all_days"], r["episodes"]
    L = [f"# Πότε ξανανοίγει το φίλτρο αγοράς ({pd.Timestamp(r['asof']):%d/%m/%Y})", "",
         "Μόνο για ενημέρωση: το bot δεν αλλάζει τίποτα. Ιστορικά στοιχεία του Nasdaq-100, όχι πρόβλεψη.", "",
         f"- Nasdaq-100: **{num(r['close'])}** · EMA {n}: **{num(r['ema'])}** · απόσταση **{pct(r['gap'], 1)}** "
         f"(πριν από 5 συνεδριάσεις {pct(r['gap_5d_ago'], 1)})",
         f"- Συνεχόμενες συνεδριάσεις κάτω από το φίλτρο: **{r['days_below']}**",
         f"- Για να ανοίξει το φίλτρο, ο δείκτης πρέπει να κλείσει περίπου **{pct(r['need'], 1)}** πιο ψηλά "
         f"(ο EMA κινείται {pct(r['ema_5d_change'], 1)} την εβδομάδα).", "",
         f"Παρόμοιες μέρες στο παρελθόν: απόσταση {pct(r['gap'] - BAND, 1)} έως {pct(r['gap'] + BAND, 1)}, "
         f"ύστερα από τουλάχιστον {MIN_BELOW} συνεδριάσεις κάτω από τον EMA.", "",
         "| | Δείγμα | Διάμεσος αναμονής (συν.) | " + " | ".join(f"Μέσα σε {h} συν." for h in HORIZONS)
         + " | Έμεινε πάνω 10 συν. μετά | Χειρότερη πτώση 60 συν. (διάμεσος / κακό 10%) |",
         "|---|---|---|" + "---|" * len(HORIZONS) + "---|---|"]
    for name, s in (("Όλες οι μέρες", a), ("Μόνο η πρώτη μέρα κάθε επεισοδίου", e)):
        if not s.get("n"):
            L.append(f"| {name} | 0 |" + " — |" * (len(HORIZONS) + 3))
            continue
        L.append(f"| {name} | {s['n']} | {s['median']:.0f} | " + " | ".join(share(s['within'][h]) for h in HORIZONS)
                 + f" | {share(s['stayed10'])} | {pct(s['low60_median'], 1)} / {pct(s['low60_p10'], 1)} |")
    L += ["", "**Επεισόδια** (πρώτη παρόμοια μέρα · συνεδριάσεις ως το άνοιγμα του φίλτρου · έμεινε πάνω 10 συν.):", ""]
    for x in r["episode_list"][-25:]:
        w = "δεν άνοιξε ακόμα (σημερινό επεισόδιο)" if x["wait"] is None or pd.isna(x["wait"]) else f"{int(x['wait'])} συν."
        st = "" if x["stayed10"] is None or pd.isna(x["stayed10"]) else (" · έμεινε πάνω" if x["stayed10"] else " · ξαναέπεσε κάτω")
        L.append(f"- {pd.Timestamp(x['date']):%d/%m/%Y} ({pct(x['gap'], 1)}): {w}{st}")
    return "\n".join(L) + "\n"


def main() -> None:
    p = Params.from_dict(CONFIG["strategy"])
    df = daily(CONFIG["market_symbol"], start="1985-01-01")
    df = df[df.index < pd.Timestamp.today().normalize()]           # μόνο ολοκληρωμένα κεριά, όπως το bot
    r = study(df["Close"], p.ema_slow)
    out = Path(__file__).resolve().parent.parent / "reports"
    (out / "filter_wait.md").write_text(report(r, p.ema_slow), encoding="utf-8")
    (out / "filter_wait.json").write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(report(r, p.ema_slow))


if __name__ == "__main__":
    main()
