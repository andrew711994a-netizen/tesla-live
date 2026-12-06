"""Έρευνα: πόσο ρίσκο ανά συναλλαγή; Τι να περιμένει ο χρήστης με 10.000 €.

Ίδιοι κανόνες, ίδιες μετοχές, ίδια 8 θέσεις και χωρίς μόχλευση (1:1)· αλλάζει μόνο το ρίσκο ανά συναλλαγή
(0,5% έως 1,5%), με συνολικό ρίσκο 8 × αυτό. Για κάθε επίπεδο: απόδοση τον χρόνο, χειρότερη πτώση, Sharpe,
χειρότερο ημερολογιακό έτος, τυπικό και χειρότερο 12μηνο, και πόσες φορές η πτώση ξεπέρασε το −15% (εκεί το
πραγματικό bot σταματά τις αγορές μέχρι να το ξαναξεκινήσει ο χρήστης· το backtest συνεχίζει, για να φαίνεται πόσο
συχνά θα συνέβαινε). Ποσά σε ευρώ μόνο για ένα υποθετικό κεφάλαιο 10.000 €, όχι για τον λογαριασμό του χρήστη.

Μόνο ενημέρωση: το bot δεν αλλάζει. Εκτέλεση: python -m bot.research_risk → reports/research_risk.md και .json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import CONFIG, Costs, Risk, fills, num, run, stats
from .data import load_all
from .research_params import OTHER
from .strategy import Params

ROOT = Path(__file__).resolve().parent.parent
LEVELS = [0.005, 0.0075, 0.01, 0.0125, 0.015]
CAPITAL = 10_000
BRAKE = 0.15
SETS = [("A", "Οι 49 μετοχές του bot, 2016–σήμερα", "2016-01-01"),
        ("A22", "Οι 49 μετοχές του bot, 2022–σήμερα", "2022-01-01"),
        ("B", "60 μετοχές που το bot δεν έχει δει, 2016–σήμερα", "2016-01-01")]


def brake_hits(eq: pd.Series) -> int:
    """Πόσες φορές η πτώση από το υψηλότερο σημείο πέρασε το −15% (μετρά ξανά μόνο μετά από νέο υψηλό)."""
    peak, armed, n = -np.inf, True, 0
    for v in eq.values:
        if v > peak:
            peak, armed = v, True
        if armed and v / peak - 1 <= -BRAKE:
            n, armed = n + 1, False
    return n


def profile(res: dict) -> dict:
    eq = res["equity"]
    st = stats(res)
    yearly = eq.resample("YE").last()
    yr = yearly.pct_change()
    yr.iloc[0] = yearly.iloc[0] / res["initial"] - 1
    m = eq.resample("ME").last()
    r12 = (m / m.shift(12) - 1).dropna()
    return {"cagr": st["cagr"], "max_dd": st["max_dd"], "sharpe": st["sharpe"], "trades": st["trades"],
            "worst_year": float(yr.min()), "worst_year_at": int(yr.idxmin().year), "loss_years": int((yr < 0).sum()),
            "years": int(len(yr)), "r12_median": float(r12.median()), "r12_p10": float(r12.quantile(0.10)),
            "r12_worst": float(r12.min()), "brake": brake_hits(eq),
            "invested": float(1 - (res["cash"] / res["equity"]).clip(0, 1).mean())}


def pct(x: float, d: int = 1) -> str:
    s = f"{x * 100:.{d}f}%" if x >= 0 and d == 2 else f"{x * 100:+.{d}f}%"
    return s.replace(".", ",")


def eur(x: float) -> str:
    return f"{x * CAPITAL:+,.0f} €".replace(",", ".")


def main() -> None:
    p = Params.from_dict(CONFIG["strategy"])
    rk = CONFIG["risk"]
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
    U = {"A": {s: raw[s] for s in uni_a if s in raw},
         "B": {s: raw[s] for s in uni_b if s in raw and raw[s].index[0] <= pd.Timestamp("2015-01-01")}}
    U["A22"] = U["A"]

    out = {}
    for key, _, start in SETS:
        out[key] = {}
        for r in LEVELS:
            risk = Risk(r, rk["max_positions"], r * rk["max_positions"], rk["max_notional"], True)
            out[key][r] = profile(run(U[key], p, risk, costs, start, None, market, initial=CAPITAL, **fl))

    cur = rk["risk_per_trade"]
    md = ["# Πόσο ρίσκο ανά συναλλαγή; Τι να περιμένεις με 10.000 €", "",
          f"Δεδομένα έως {market.index[-1]:%d/%m/%Y}. Ίδιοι κανόνες, 8 θέσεις, χωρίς μόχλευση (1:1), κόστη όπως στο bot· "
          f"αλλάζει μόνο το ρίσκο ανά συναλλαγή. Σήμερα: **{pct(cur, 2)}**. Τα ευρώ είναι για υποθετικά 10.000 €.", "",
          "Μόνο ενημέρωση· το bot δεν αλλάζει χωρίς έγκριση. Το παρελθόν δεν εγγυάται το μέλλον: στις 60 μετοχές που "
          "δεν είχε δει η στρατηγική τα αποτελέσματα είναι πιο χαμηλά, και αυτά είναι τα πιο ρεαλιστικά.", ""]
    for key, title, _ in SETS:
        md += [f"## {title}", "",
               "| Ρίσκο ανά συναλλαγή | Ανά έτος | Με 10.000 € τον χρόνο (περίπου) | Χειρότερη πτώση | Sharpe | "
               "Τυπικό 12μηνο | Κακό 12μηνο (1 στα 10) | Χειρότερο 12μηνο | Χειρότερο έτος | Χρονιές με ζημιά | "
               "Φορές κάτω από −15% | Μέσο ποσοστό κεφαλαίου σε θέσεις |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in LEVELS:
            x = out[key][r]
            mark = " **(σήμερα)**" if abs(r - cur) < 1e-9 else ""
            md.append(f"| {pct(r, 2)}{mark} | {pct(x['cagr'], 1)} | {eur(x['cagr'])} | {pct(x['max_dd'], 1)} "
                      f"({eur(x['max_dd'])}) | {num(x['sharpe'])} | {pct(x['r12_median'], 1)} | {pct(x['r12_p10'], 1)} | "
                      f"{pct(x['r12_worst'], 1)} | {pct(x['worst_year'], 1)} ({x['worst_year_at']}) | "
                      f"{x['loss_years']} από {x['years']} | {x['brake']} | {pct(x['invested'], 0).lstrip('+')} |")
        md.append("")
    md += ["**Πώς να το διαβάσεις:** «Τυπικό 12μηνο» = τι έβγαζε συνήθως σε έναν χρόνο· «Κακό 12μηνο» = σε 1 από τα "
           "10 δωδεκάμηνα έβγαλε αυτό ή χειρότερα. «Φορές κάτω από −15%» = πόσες φορές το πραγματικό bot θα είχε "
           "σταματήσει τις αγορές (φρένο ασφαλείας) και θα χρειαζόταν απόφαση του χρήστη για να συνεχίσει.", ""]
    (ROOT / "reports" / "research_risk.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (ROOT / "reports" / "research_risk.json").write_text(
        json.dumps({"data_to": f"{market.index[-1]:%Y-%m-%d}",
                    "results": {k: {str(r): v for r, v in d.items()} for k, d in out.items()}},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
