"""Οι μέθοδοι γραφήματος του bot/chart_methods.py σε ημερήσια κεριά μετοχών: βοηθούν να διαλέξουμε τι και πότε αγοράζουμε;

Κανόνες, γραμμένοι πριν από τα αποτελέσματα:
- Μόνο αγορές (όπως το bot, 1:1), είσοδος στο επόμενο άνοιγμα, έως 20 συνεδριάσεις, μία θέση ανά μετοχή και μέθοδο.
- Δύο έξοδοι: «δική της» = stop της μεθόδου και στόχος 2R · «του bot» = stop 2×ATR και στόχος 3×ATR.
- Κόστη: spread, χρέωση μετατροπής 0,7% στο κέρδος/ζημιά, stop και στόχος όπως τα εκτελεί η Capital.com.
- Πλεονέκτημα = αποτέλεσμα μείον την απόδοση όλων των μετοχών της λίστας (ίσα βάρη) στις ίδιες ακριβώς μέρες, σε R.
  Έτσι μια μέθοδος δεν παίρνει πόντους επειδή η αγορά ανέβαινε.
- Περνά αν σε καθένα από τα τρία τεστ έχει ≥ 100 συναλλαγές, θετικό μέσο R και θετικό πλεονέκτημα, και p < 0,05 με
  διόρθωση Holm για όλες τις δοκιμές (συστάδες ανά μήνα). Μόνο ό,τι περνά πάει σε σύγκριση χαρτοφυλακίου με το bot.

Δεν αλλάζει τίποτα στο bot. Εκτέλεση: python -m bot.research_charts → reports/research_charts.md και .json
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .backtest import CONFIG, ROOT, num
from .chart_methods import METHODS, Bars, clean
from .research_params import OTHER
from .research_systems import FEE, SIDE, TESTS, snapshot
from .strategy import Params, signals

HOLD, FILLS = 20, CONFIG["fills"]
REF = {"_bot": "Τα σημερινά σήματα του bot", "_random": "Έλεγχος: τυχαίες μέρες"}
EXITS = {"M": "δική της", "S": "του bot"}
D: dict = {}


def index_levels(data: dict) -> tuple[pd.Series, pd.Series]:
    """Επίπεδο της λίστας με ίσα βάρη, στο άνοιγμα και στο κλείσιμο κάθε μέρας."""
    c = pd.DataFrame({s: d["Close"] for s, d in data.items()})
    o = pd.DataFrame({s: d["Open"] for s, d in data.items()})
    night, day = (o / c.shift() - 1).mean(axis=1).fillna(0), (c / o - 1).mean(axis=1).fillna(0)
    close = ((1 + night) * (1 + day)).cumprod()
    return close / (1 + day), close


def trades(df: pd.DataFrame, b: Bars, sig: dict[int, float], mode: str, io: np.ndarray, ic: np.ndarray) -> list[tuple]:
    out, free = [], 0
    for i in sorted(sig):
        e = i + 1
        if i < free or e >= b.n:
            continue
        entry = b.o[e]
        stop = sig[i] if mode == "M" else b.c[i] - 2 * b.atr[i]
        tp = b.c[i] + (2 * (b.c[i] - stop) if mode == "M" else 3 * b.atr[i])
        if not stop < entry < tp:
            continue
        risk, up, dn = entry - stop, tp * (1 + FILLS["tp_shift"]), stop * (1 + FILLS["stop_shift"])
        for j in range(e, min(e + HOLD, b.n)):
            mid = (io[j] + ic[j]) / 2
            if j > e and (b.o[j] <= dn or b.o[j] >= up):
                px, ref = b.o[j], io[j]
            elif b.l[j] <= dn:
                px, ref = stop, mid
            elif b.h[j] >= up:
                px, ref = tp, mid
            elif j == e + HOLD - 1:
                px, ref = b.c[j], ic[j]
            else:
                continue
            gross = px / entry - 1
            net = gross - 2 * SIDE - FEE * abs(gross)
            rk = risk / entry
            out.append((df.index[e], net / rk, (net - (ref / io[e] - 1)) / rk, net))
            free = j
            break
    return out


def stock_job(key):
    lst, s = key
    df, (io, ic) = D[lst][s], D[f"i{lst}"]
    io, ic = io.reindex(df.index).to_numpy(), ic.reindex(df.index).to_numpy()
    b = Bars(df["Open"], df["High"], df["Low"], df["Close"])
    rng = np.random.default_rng(sum(map(ord, s)))
    bot = signals(df, Params.from_dict(CONFIG["strategy"]))["long_sig"].fillna(False).to_numpy(bool)
    sigs = {k: clean(b, fn(b)) for k, (_, fn) in METHODS.items()}
    sigs["_bot"] = {int(i): b.c[i] - 2 * b.atr[i] for i in np.flatnonzero(bot)}
    sigs["_random"] = {int(i): b.c[i] - 2 * b.atr[i] for i in np.flatnonzero(rng.random(b.n) < 0.05)}
    return lst, {(k, m): trades(df, b, sg, m, io, ic) for k, sg in sigs.items() for m in EXITS}


def cluster_p(t: pd.DataFrame) -> float:
    """Μονόπλευρο p για μέσο πλεονέκτημα > 0, με συστάδες ανά μήνα εισόδου."""
    e = t["ex"] - t["ex"].mean()
    g = e.groupby(t["d"].dt.to_period("M")).sum()
    se = math.sqrt((g ** 2).sum() * len(g) / max(len(g) - 1, 1)) / len(t)
    return 0.5 * math.erfc(t["ex"].mean() / se / math.sqrt(2)) if se > 0 else 1.0


def holm(ps: dict) -> dict:
    out, worst = {}, 0.0
    for n, k in enumerate(sorted(ps, key=ps.get)):
        worst = max(worst, min(1.0, ps[k] * (len(ps) - n)))
        out[k] = worst
    return out


def main() -> None:
    snap = snapshot()
    for lst, syms in (("A", list(CONFIG["universe"])), ("B", OTHER)):
        D[lst] = {s: snap[s] for s in syms if s in snap and len(snap[s]) > 400}
        D[f"i{lst}"] = index_levels(D[lst])
    raw: dict = {}
    with ProcessPoolExecutor(os.cpu_count() or 2, mp_context=mp.get_context("fork")) as ex:
        for lst, res in ex.map(stock_job, [(l, s) for l in "AB" for s in D[l]]):
            for k, v in res.items():
                raw.setdefault(k, {}).setdefault(lst, []).extend(v)
    table, ps = {}, {}
    for (k, m), by in raw.items():
        parts = {}
        for t, (lst, a, z) in TESTS.items():
            f = pd.DataFrame(by.get(lst, []), columns=["d", "r", "ex", "net"])
            parts[t] = f[(f["d"] >= a) & (f["d"] <= z)]
        al = pd.concat(parts.values())
        row = {"tests": {t: {"n": len(f), "r": f["r"].mean(), "ex": f["ex"].mean()} for t, f in parts.items()},
               "n": len(al), "win": (al["net"] > 0).mean(), "r": al["r"].mean(), "ex": al["ex"].mean(),
               "p": cluster_p(al) if len(al) > 30 else 1.0}
        table[(k, m)] = row
        if not k.startswith("_"):
            ps[(k, m)] = row["p"]
    adj = holm(ps)
    f2 = lambda x: "–" if x != x else ("+" if x >= 0 else "") + num(x)
    lines, passed = [], []
    for key in sorted(ps, key=lambda q: -np.nan_to_num(table[q]["ex"], nan=-9)):
        r = table[key]
        why = []
        if min(t["n"] for t in r["tests"].values()) < 100:
            why.append("λίγες συναλλαγές")
        if not all(t["r"] > 0 for t in r["tests"].values()):
            why.append("χάνει σε τεστ")
        if not all(t["ex"] > 0 for t in r["tests"].values()):
            why.append("πίσω από την αγορά σε τεστ")
        if adj[key] >= 0.05:
            why.append("μπορεί να είναι τύχη")
        if not why:
            passed.append(key)
        r |= {"holm": adj[key], "fail": why}
        lines.append((key, r))
    line = lambda name, m, r, res: (f"| {name} | {EXITS[m]} | {r['n']} | {r['win'] * 100:.0f}% | {f2(r['r'])} | "
                                    + " / ".join(f2(t["ex"]) for t in r["tests"].values()) + f" | {f2(r['ex'])} | {res} |")
    out = ["# Μέθοδοι γραφήματος σε ημερήσια κεριά", "",
           f"{len(METHODS)} μέθοδοι × 2 έξοδοι, {len(D['A'])} μετοχές του bot και {len(D['B'])} άλλες, 2016 – 18/12/2026, με κόστη. "
           "Κανόνες και κριτήριο γράφτηκαν πριν από τα αποτελέσματα (δες την αρχή του `bot/research_charts.py`). Δεν αλλάζει τίποτα στο bot.", "",
           "**Πλεονέκτημα** = μέσο αποτέλεσμα ανά συναλλαγή, σε R, πέρα από όσα έκανε η λίστα των μετοχών τις ίδιες μέρες. "
           "T1 = μετοχές του bot 2016–21, T2 = 2022–σήμερα, T3 = άλλες 60 μετοχές.", "",
           "| Μέθοδος | Έξοδος | Συναλλαγές | Επιτυχία | Μέσο R | Πλεονέκτημα T1 / T2 / T3 | Πλεονέκτημα συνολικά | Κρίση |",
           "|---|---|---|---|---|---|---|---|"]
    out += [line(f"**{REF[k]}**", m, table[(k, m)], f"αναφορά (p {num(table[(k, m)]['p'], 3)})") for k, m in (("_bot", "S"), ("_random", "S"))]
    out += [line(METHODS[k][0], m, r, "✔ περνά" if not r["fail"] else "✘ " + "; ".join(r["fail"])) for (k, m), r in lines]
    out += ["", "## Συμπέρασμα", "",
            ("- Πέρασαν: " + ", ".join(f"{METHODS[k][0]} (έξοδος {EXITS[m]})" for k, m in passed) + ". Επόμενο βήμα: σύγκριση χαρτοφυλακίου με το bot."
             if passed else "- **Καμία μέθοδος δεν πέρασε όλους τους ελέγχους.**"),
            "- «Δεν πέρασε» σημαίνει ότι δεν αποδείχθηκε πλεονέκτημα με αυτούς τους σταθερούς κανόνες. Ένας άνθρωπος που σχεδιάζει με το μάτι μπορεί να διαλέγει αλλιώς, και αυτό δεν μετριέται εδώ.",
            "- Κύματα Elliott και Gann δεν δοκιμάστηκαν: δεν έχουν έναν σταθερό κανόνα που να δίνει το ίδιο σήμα σε όλους.", "",
            "## Οι κανόνες", ""] + [f"- **{n}**: {' '.join((fn.__doc__ or '').split())}" for n, fn in METHODS.values()]
    (ROOT / "reports" / "research_charts.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    (ROOT / "reports" / "research_charts.json").write_text(
        json.dumps({f"{k}|{m}": r for (k, m), r in table.items()}, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
