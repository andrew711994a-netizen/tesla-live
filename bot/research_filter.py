"""Έρευνα: καλύτερο φίλτρο αγοράς (πότε σταματά και πότε ξαναρχίζει το bot τις νέες αγορές).

Σήμερα: νέες αγορές μόνο όταν ο Nasdaq-100 κλείνει πάνω από τον EMA 150. Τον Νοέμβριο 2026 το φίλτρο έμεινε
κλειστό πάνω από 5 εβδομάδες, ενώ ο δείκτης είχε ήδη ανέβει +10% από το χαμηλό. Ερώτηση: ένα φίλτρο που
ξανανοίγει νωρίτερα (ή κλείνει μόνο όταν η τάση πέφτει πραγματικά) βγάζει περισσότερα με το ίδιο ρίσκο;

Μόνο το φίλτρο αλλάζει· σήματα, έξοδοι, ρίσκο, κόστη και εκτέλεση stop/στόχου όπως στο bot.
Η σύγκριση και ο κανόνας απόφασης είναι ίδιοι με το bot/research_edge.py (γραμμένοι πριν τρέξει η έρευνα):
  α) με ίδιο ρίσκο κερδίζει το σημερινό bot και στα τρία τεστ (A 2016–21, A 2022–σήμερα, B = 60 άγνωστες μετοχές),
  β) A και B μαζί: p < 0,05 (μονόπλευρο, block bootstrap),
  γ) σε κανένα τεστ η χειρότερη πτώση δεν μεγαλώνει πάνω από 2 μονάδες,
  δ) ανά σήμα: τα σήματα που προσθέτει (ή αφαιρεί) η παραλλαγή βελτιώνουν το άθροισμα R χωριστά στα A και στα B,
  ε) οι γειτονικές τιμές κερδίζουν κι αυτές (A και B μαζί).

Δεν αλλάζει τίποτα στο bot.  Εκτέλεση: python -m bot.research_filter  → reports/research_filter.md και .json
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import CONFIG, Costs, Risk, every_signal, fills, num, pct, run, stats
from .data import load_all
from .research_edge import (N_BOOT, P_LEVEL, PORT_HEAD, TESTS, cell, compare_curves, diff_cells, log_ret,
                            verdict)
from .research_params import OTHER
from .strategy import Params, _ema

ROOT = Path(__file__).resolve().parent.parent


def variants(close: pd.Series) -> list[tuple[str, str, pd.Series, list[tuple[str, pd.Series]]]]:
    """(κλειδί, περιγραφή, φίλτρο, γειτονικές τιμές). Φίλτρο: μέρα σήματος → True = επιτρέπονται νέες αγορές."""
    def above(n):
        return close > _ema(close, n)

    def slope_ok(n=150, k=10):           # κλειστό μόνο όταν είναι κάτω ΚΑΙ ο EMA πέφτει
        e = _ema(close, n)
        return (close > e) | (e > e.shift(k))

    def fast_reentry(f=50, n=150):       # ξανανοίγει όταν περάσει πάνω από τον γρήγορο EMA
        return above(n) | above(f)

    def hold_off(n=150, d=0.03):         # κλείνει μόνο όταν πέσει d κάτω από τον EMA
        return close > _ema(close, n) * (1 - d)

    return [
        ("ema100", "Φίλτρο με EMA 100 (πιο γρήγορο)", above(100), [("EMA 80", above(80)), ("EMA 120", above(120))]),
        ("ema200", "Φίλτρο με EMA 200 (πιο αργό)", above(200), [("EMA 180", above(180)), ("EMA 220", above(220))]),
        ("fast50", "Ξανανοίγει όταν ο δείκτης περάσει πάνω από τον EMA 50", fast_reentry(50),
         [("EMA 40", fast_reentry(40)), ("EMA 60", fast_reentry(60))]),
        ("slope", "Κλειστό μόνο όταν είναι κάτω από τον EMA 150 και ο EMA πέφτει (10 μέρες)", slope_ok(150, 10),
         [("5 μέρες", slope_ok(150, 5)), ("20 μέρες", slope_ok(150, 20))]),
        ("band3", "Κλείνει μόνο όταν πέσει 3% κάτω από τον EMA 150", hold_off(150, 0.03),
         [("2%", hold_off(150, 0.02)), ("4%", hold_off(150, 0.04))]),
        ("none", "Χωρίς φίλτρο αγοράς (για σύγκριση)", pd.Series(True, index=close.index), []),
    ]


def main() -> None:
    p = Params.from_dict(CONFIG["strategy"])
    rk = CONFIG["risk"]
    risk = Risk(rk["risk_per_trade"], rk["max_positions"], rk["max_total_risk"], rk["max_notional"], True)
    risk_nf = replace(risk, use_market_filter=False)
    costs = Costs(**CONFIG["costs"])
    fl = fills()
    msym = CONFIG["market_symbol"]
    uni_a = list(CONFIG["universe"])
    uni_b = [s for s in OTHER if s not in uni_a]
    raw = {}
    for s in sorted(set(uni_a + uni_b + [msym])):
        try:
            raw.update(load_all([s]))
        except Exception as e:
            print(f"χωρίς δεδομένα {s}: {e}")
    market = raw[msym]
    close = market["Close"]
    U = {"A": {s: raw[s] for s in uni_a if s in raw},
         "B": {s: raw[s] for s in uni_b if s in raw and raw[s].index[0] <= pd.Timestamp("2015-01-01")}}

    cache: dict = {}

    def curves(key: str, allow: pd.Series | None) -> dict:
        if key not in cache:
            out = {}
            for label, u, start, end in TESTS:
                if allow is None:      # το σημερινό bot, με τον δικό του μηχανισμό φίλτρου
                    res = run(U[u], p, risk, costs, start, end, market, **fl)
                else:
                    res = run(U[u], p, risk_nf, costs, start, end, market, allow=allow, **fl)
                out[label] = {"stats": stats(res), "lr": log_ret(res["equity"]),
                              "invested": float(1 - (res["cash"] / res["equity"]).clip(0, 1).mean())}
            cache[key] = out
        return cache[key]

    base = curves("base", None)
    base_allow = close > _ema(close, p.ema_slow)
    check = curves("check", base_allow)       # το ίδιο φίλτρο μέσω allow: πρέπει να βγαίνει ακριβώς το ίδιο
    exact = all(abs(check[t]["stats"]["cagr"] - base[t]["stats"]["cagr"]) < 1e-9 for t, *_ in TESTS)

    # Κάθε σήμα χωρίς φίλτρο, για τον έλεγχο (δ)
    rows = []
    for u, data in U.items():
        res = run(data, p, every_signal(risk_nf), costs, "2016-01-01", None, market, **fl)
        for t in res["trades"]:
            ix = data[t["symbol"]].index
            i = int(ix.get_loc(t["entry_date"]))
            if i == 0:
                continue
            rows.append({"uni": u, "sig_date": ix[i - 1], "r": t["r"]})
    sig = pd.DataFrame(rows)

    def at(series: pd.Series, dates: pd.Series) -> np.ndarray:
        return series.reindex(dates).fillna(True).astype(bool).to_numpy()

    def sig_check(allow: pd.Series) -> dict:
        out = {}
        for u in ("A", "B"):
            g = sig[sig["uni"] == u]
            v, b = at(allow, g["sig_date"]), at(base_allow, g["sig_date"])
            add, rem = g["r"][v & ~b], g["r"][b & ~v]
            out[u] = {"added": int(len(add)), "added_r": float(add.mean()) if len(add) else 0.0,
                      "removed": int(len(rem)), "removed_r": float(rem.mean()) if len(rem) else 0.0,
                      "net": float(add.sum() - rem.sum())}
        out["ok"] = all(out[u]["net"] > 0 for u in ("A", "B"))
        return out

    vs = variants(close)
    family = len([v for v in vs if v[0] != "none"])
    summary: dict = {"data_to": f"{close.index[-1]:%Y-%m-%d}", "exact": exact, "variants": {}}
    md = ["# Έρευνα: καλύτερο φίλτρο αγοράς", "",
          f"Δεδομένα έως {close.index[-1]:%d/%m/%Y}. A = οι {len(U['A'])} μετοχές του bot· B = {len(U['B'])} μετοχές "
          "που το bot δεν έχει δει. Αλλάζει μόνο το φίλτρο του Nasdaq-100· όλα τα υπόλοιπα όπως στο bot.", "",
          "**Κανόνας (γραμμένος πριν τρέξει):** περνά μόνο ό,τι με ίδιο ρίσκο κερδίζει και στα 3 τεστ, με p < 0,05 "
          "στα A και B μαζί, χωρίς πτώση μεγαλύτερη κατά 2+ μονάδες, με τα σήματα που προσθέτει/αφαιρεί να "
          "βελτιώνουν το R χωριστά σε A και B, και με γειτονικές τιμές που κερδίζουν κι αυτές.", "",
          f"Έλεγχος μηχανισμού (το σημερινό φίλτρο μέσω της έρευνας βγάζει ακριβώς το ίδιο): {'✓' if exact else '✗ ΠΡΟΣΟΧΗ'}", "",
          "| | " + " | ".join(f"{t}: ανά έτος / πτώση / Sharpe" for t, *_ in TESTS) + " |",
          "|---|" + "---|" * len(TESTS),
          "| **Σημερινό bot (EMA 150)** | " + " | ".join(cell(base[t]["stats"]) for t, *_ in TESTS) + " |", "",
          "## Παραλλαγές", "", PORT_HEAD]
    sig_lines, nb_lines, passed = [], [], []
    for key, label, allow, neigh in vs:
        allow = allow.fillna(False)
        cv = curves(key, allow)
        cmp = compare_curves(cv, base, N_BOOT)
        sc = sig_check(allow)
        verd, ok = verdict(cmp, sc["ok"], family)
        nb = []
        if ok:
            for nl, na in neigh:
                ncmp = compare_curves(curves(f"{key}:{nl}", na.fillna(False)), base, N_BOOT)
                nb.append((nl, ncmp["pooled"]["diff"], ncmp["pooled"]["p"]))
            if nb and not all(d > 0 for _, d, _ in nb):
                verd, ok = "➖ δεν αποδείχθηκε (οι γειτονικές τιμές δεν κερδίζουν)", False
            nb_lines.append(f"- {label}: " + " · ".join(f"{n} {pct(d)} (p {num(pv)})" for n, d, pv in nb))
        if ok:
            passed.append(label)
        md.append(f"| {label} | " + " | ".join(cell(cv[t]["stats"]) for t, *_ in TESTS) + f" | {diff_cells(cmp)} | {verd} |")
        sig_lines.append(f"| {label} | " + " | ".join(
            f"+{sc[u]['added']} ({num(sc[u]['added_r'])}R) / −{sc[u]['removed']} ({num(sc[u]['removed_r'])}R) / {num(sc[u]['net'])}R"
            for u in ("A", "B")) + f" | {'✓' if sc['ok'] else '✗'} |")
        open_days = float(allow.reindex(close.index[close.index >= "2016-01-01"]).mean())
        summary["variants"][key] = {"label": label, "verdict": verd, "passed": ok, "open_share": open_days,
                                    "pooled": cmp["pooled"], "tests": cmp["tests"], "dd_ok": cmp["dd_ok"],
                                    "stats": cmp["stats"], "signals": sc, "neighbours": nb}
    md += ["", "## Ανά σήμα (κάθε σήμα σαν να αγοράστηκε, 2016–σήμερα)", "",
           "Σήματα που προσθέτει (μέσο R) / που αφαιρεί (μέσο R) / καθαρή αλλαγή στο άθροισμα R.", "",
           "| Παραλλαγή | A | B | Βελτιώνει και τα δύο |", "|---|---|---|---|"] + sig_lines
    if nb_lines:
        md += ["", "## Γειτονικές τιμές (με ίδιο ρίσκο, A και B μαζί, ανά έτος)", ""] + nb_lines
    md += ["", "## Συμπέρασμα", "",
           ("Περνούν όλους τους ελέγχους: " + "; ".join(passed) + ". Πρόταση προς τον χρήστη· τίποτα δεν αλλάζει "
            "στο bot χωρίς την έγκρισή του.") if passed else
           "Καμία παραλλαγή δεν πέρασε όλους τους ελέγχους. Το σημερινό φίλτρο (EMA 150) μένει."]
    out = ROOT / "reports"
    (out / "research_filter.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o
    (out / "research_filter.json").write_text(json.dumps(clean(summary), ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
