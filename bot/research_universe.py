"""Έρευνα: περισσότερες μετοχές για το bot.

Με 49 μετοχές τα σήματα είναι λίγα (περίπου 3 την εβδομάδα) και συχνά το bot έχει αδιάθετα χρήματα. Ερώτηση:
αν ψάχνει σήματα σε μεγαλύτερη λίστα μεγάλων αμερικανικών μετοχών, με τους ίδιους κανόνες και τα ίδια όρια
(8 θέσεις, 0,75% ρίσκο), βγάζει περισσότερα με το ίδιο ρίσκο;

Για να μη «διαλέξουμε» μετοχές που ξέρουμε ότι πήγαν καλά, οι νέες μετοχές είναι δύο ΚΑΙΝΟΥΡΓΙΕΣ ομάδες, που δεν
έχουν χρησιμοποιηθεί σε καμία έρευνα, μεγάλες εταιρείες από όλους τους κλάδους με ιστορικό από το 2015:
  C: προστίθεται στις μετοχές του bot (A)  → τεστ A 2016–21 και A 2022–σήμερα
  D: προστίθεται στις 60 άγνωστες (B)      → τεστ B 2016–σήμερα
Σύγκριση και κανόνας απόφασης όπως στο bot/research_edge.py (γραμμένα πριν τρέξει):
  α) με ίδιο ρίσκο κερδίζει και στα τρία τεστ, β) p < 0,05 στα A και B μαζί, γ) πτώση όχι πάνω από 2 μονάδες
  χειρότερη, δ) τα σήματα των νέων μετοχών (κάθε σήμα σαν να αγοράστηκε) έχουν θετικό μέσο R και στο C και στο D,
  ε) γειτονική τιμή: με τις μισές νέες μετοχές κερδίζει κι αυτή.
Σημείωση: αν περάσει, κάθε νέα μετοχή πρέπει να υπάρχει και στην Capital.com πριν μπει στο bot.

Δεν αλλάζει τίποτα στο bot.  Εκτέλεση: python -m bot.research_universe  → reports/research_universe.md και .json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import CONFIG, Costs, Risk, every_signal, fills, num, pct, run, stats
from .data import load_all
from .research_edge import N_BOOT, PORT_HEAD, TESTS, cell, compare_curves, diff_cells, log_ret, verdict
from .research_params import OTHER

ROOT = Path(__file__).resolve().parent.parent

NEW_C = ["ACN", "TMUS", "PM", "MO", "CL", "KMB", "GIS", "MDLZ", "HSY", "STZ", "YUM", "CMCSA", "EA", "TTWO",
         "ADSK", "FTNT", "PANW", "ANET", "MCHP", "NXPI", "MRVL", "ON", "SWKS", "TER", "REGN", "VRTX", "BIIB",
         "ZTS", "IDXX", "EW", "BSX", "BDX", "HCA", "HUM", "MCK", "CAH", "EBAY", "F", "GM", "DG"]
NEW_D = ["TRV", "ALL", "PGR", "CB", "AIG", "MET", "PRU", "AFL", "MMC", "AON", "COF", "BK", "STT", "TROW",
         "NOC", "GD", "LHX", "ITW", "EMR", "ETN", "PH", "ROK", "CMI", "PCAR", "FDX", "WM", "RSG", "GWW", "FAST",
         "KR", "SYY", "PSX", "MPC", "VLO", "OXY", "KMI", "WMB", "EXC", "AMT", "EQIX"]


def main() -> None:
    from .strategy import Params
    p = Params.from_dict(CONFIG["strategy"])
    rk = CONFIG["risk"]
    risk = Risk(rk["risk_per_trade"], rk["max_positions"], rk["max_total_risk"], rk["max_notional"], True)
    costs = Costs(**CONFIG["costs"])
    fl = fills()
    msym = CONFIG["market_symbol"]
    uni_a = list(CONFIG["universe"])
    uni_b = [s for s in OTHER if s not in uni_a]
    used = set(uni_a) | set(uni_b)
    new_c = [s for s in NEW_C if s not in used]
    new_d = [s for s in NEW_D if s not in used and s not in new_c]
    raw = {}
    for s in sorted(set(uni_a + uni_b + new_c + new_d + [msym])):
        try:
            raw.update(load_all([s]))
        except Exception as e:
            print(f"χωρίς δεδομένα {s}: {e}")
    market = raw[msym]
    old = pd.Timestamp("2015-01-01")

    def have(lst, need_old=False):
        return {s: raw[s] for s in lst if s in raw and (not need_old or raw[s].index[0] <= old)}

    A, B = have(uni_a), have(uni_b, True)
    C, D = have(new_c, True), have(new_d, True)
    half_c, half_d = dict(list(C.items())[::2]), dict(list(D.items())[::2])
    setups = {"base": {"A": A, "B": B}, "full": {"A": A | C, "B": B | D}, "half": {"A": A | half_c, "B": B | half_d}}

    def curves(U: dict) -> dict:
        out = {}
        for label, u, start, end in TESTS:
            res = run(U[u], p, risk, costs, start, end, market, **fl)
            out[label] = {"stats": stats(res), "lr": log_ret(res["equity"]),
                          "invested": float(1 - (res["cash"] / res["equity"]).clip(0, 1).mean())}
        return out

    cv = {k: curves(U) for k, U in setups.items()}
    full, half = compare_curves(cv["full"], cv["base"], N_BOOT), compare_curves(cv["half"], cv["base"], N_BOOT)

    def every(data: dict) -> dict:
        res = run(data, p, every_signal(risk), costs, "2016-01-01", None, market, **fl)
        r = np.array([t["r"] for t in res["trades"]], dtype=float)
        return {"n": int(len(r)), "avg_r": float(r.mean()) if len(r) else 0.0,
                "win": float((r > 0).mean()) if len(r) else 0.0}

    sig = {"A": every(A), "B": every(B), "C": every(C), "D": every(D)}
    sig_ok = sig["C"]["avg_r"] > 0 and sig["D"]["avg_r"] > 0
    verd, ok = verdict(full, sig_ok, 1)
    if ok and not half["pooled"]["diff"] > 0:
        verd, ok = "➖ δεν αποδείχθηκε (με τις μισές νέες μετοχές δεν κερδίζει)", False
    verd_h, _ = verdict(half, sig_ok, 1)

    md = ["# Έρευνα: περισσότερες μετοχές για το bot", "",
          f"Δεδομένα έως {market.index[-1]:%d/%m/%Y}. Ίδιοι κανόνες, 8 θέσεις, 0,75% ρίσκο, κόστη και εκτέλεση όπως στο bot.", "",
          f"- A = οι {len(A)} μετοχές του bot · B = {len(B)} άγνωστες μετοχές (όπως σε όλες τις έρευνες)",
          f"- C = {len(C)} νέες μετοχές που προστίθενται στο A: {', '.join(C)}",
          f"- D = {len(D)} νέες μετοχές που προστίθενται στο B: {', '.join(D)}", "",
          "**Κανόνας (γραμμένος πριν τρέξει):** περνά μόνο αν με ίδιο ρίσκο κερδίζει και στα 3 τεστ, με p < 0,05, "
          "χωρίς πτώση μεγαλύτερη κατά 2+ μονάδες, με θετικό μέσο R στα σήματα των νέων μετοχών (C και D), και αν "
          "κερδίζει και με τις μισές νέες μετοχές.", "",
          "| | " + " | ".join(f"{t}: ανά έτος / πτώση / Sharpe" for t, *_ in TESTS) + " | Μέσος χρόνος επενδυμένα |",
          "|---|" + "---|" * (len(TESTS) + 1)]
    for k, name in (("base", "**Σημερινή λίστα**"), ("half", "Με τις μισές νέες"), ("full", "Με όλες τις νέες")):
        inv = " / ".join(pct(cv[k][t]["invested"]) for t, *_ in TESTS)
        md.append(f"| {name} | " + " | ".join(cell(cv[k][t]["stats"]) for t, *_ in TESTS) + f" | {inv} |")
    md += ["", "## Σύγκριση με ίδιο ρίσκο", "", PORT_HEAD,
           f"| Με όλες τις νέες μετοχές | " + " | ".join(cell(cv['full'][t]['stats']) for t, *_ in TESTS) + f" | {diff_cells(full)} | {verd} |",
           f"| Με τις μισές νέες (γειτονική τιμή) | " + " | ".join(cell(cv['half'][t]['stats']) for t, *_ in TESTS) + f" | {diff_cells(half)} | {verd_h} |",
           "", "## Κάθε σήμα σαν να αγοράστηκε (2016–σήμερα)", "",
           "| Ομάδα | Σήματα | Επιτυχία | Μέσο R |", "|---|---|---|---|"]
    for k, name in (("A", "A (bot)"), ("C", "C (νέες)"), ("B", "B (άγνωστες)"), ("D", "D (νέες)")):
        md.append(f"| {name} | {sig[k]['n']} | {pct(sig[k]['win'])} | {num(sig[k]['avg_r'])} |")
    md += ["", "## Συμπέρασμα", "",
           ("Περνά όλους τους ελέγχους. Πρόταση προς τον χρήστη: πρώτα έλεγχος ότι κάθε νέα μετοχή υπάρχει στην "
            "Capital.com· τίποτα δεν αλλάζει στο bot χωρίς έγκριση.") if ok else
           "Δεν πέρασε όλους τους ελέγχους. Η σημερινή λίστα μένει."]
    out = ROOT / "reports"
    (out / "research_universe.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o
    summary = {"data_to": f"{market.index[-1]:%Y-%m-%d}", "C": list(C), "D": list(D), "passed": ok, "verdict": verd,
               "full": {k: full[k] for k in ("tests", "pooled", "raw", "dd_ok", "stats")},
               "half": {k: half[k] for k in ("tests", "pooled", "dd_ok")}, "signals": sig}
    (out / "research_universe.json").write_text(json.dumps(clean(summary), ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
