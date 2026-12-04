"""Έρευνα: απλοί κανόνες από τις αιτιολογίες της «AI γνώμης», σε όλο το ιστορικό.

Στο reports/research_ai.md ο Claude ξεχώρισε τα σήματα «πάμε» από τα «μικρότερα» (+0,39 R διαφορά στο ανώνυμο
δείγμα, +0,30 R μετά τη γνώση του). Οι αιτιολογίες του για τα «μικρότερα» επαναλαμβάνουν λίγα πράγματα. Εδώ γράφονται
ως κανόνες, ΠΡΙΝ δούμε τα αποτελέσματα, και δοκιμάζονται χωρίς API σε όλα τα σήματα από το 2016:
  near150  τιμή λιγότερο από 3% πάνω από τον EMA150 (κίνδυνος γρήγορης εξόδου)          γείτονες 2% / 4%
  ndx50    ο Nasdaq-100 κλείνει κάτω από τον EMA50 του                                   γείτονες EMA40 / EMA60
  ndx5     ο Nasdaq-100 έπεσε πάνω από 2% τις τελευταίες 5 συνεδριάσεις                  γείτονες 1,5% / 2,5%
  vol      ATR πάνω από 4% της τιμής (πολύ ασταθής μετοχή)                              γείτονες 3,5% / 4,5%
  gap      χάσμα πτώσης 5% ή μεγαλύτερο τις τελευταίες 10 συνεδριάσεις                  γείτονες 4% / 6%
  any      οποιοσδήποτε από τους παραπάνω                                               γείτονες: όλοι στο χαμηλό / στο υψηλό
Ενέργεια όταν ισχύει ο κανόνας: ΜΙΣΟ ρίσκο σε εκείνο το σήμα (όπως το «μικρότερα» του Claude).

Πρώτα μετράται πόσο συμφωνεί κάθε κανόνας με τις 429 γνώμες του Claude (reports/research_ai_cache.json).
Κανόνας απόφασης όπως στο bot/research_edge.py (γραμμένος πριν τρέξει): α) με ίδιο ρίσκο κερδίζει και στα τρία τεστ,
β) p < 0,05 στα A και B μαζί, γ) πτώση όχι πάνω από 2 μονάδες χειρότερη, δ) ανά σήμα: τα σήματα του κανόνα έχουν
χαμηλότερο μέσο R από τα υπόλοιπα, χωριστά στα A και στα B, ε) και οι δύο γειτονικές τιμές κερδίζουν (A και B μαζί).
Με 6 κανόνες σημειώνεται και το αυστηρό όριο p < 0,05 / 6.

Δεν αλλάζει τίποτα στο bot. Εκτέλεση: python -m bot.research_airules → reports/research_airules.md και .json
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
from .strategy import Params, _ema

ROOT = Path(__file__).resolve().parent.parent
HALF = 0.5
# κανόνας → (κεντρική τιμή, γείτονας χαμηλά, γείτονας ψηλά)
RULES = {"near150": (0.03, 0.02, 0.04), "ndx50": (50, 40, 60), "ndx5": (-0.02, -0.015, -0.025),
         "vol": (0.04, 0.035, 0.045), "gap": (-0.05, -0.04, -0.06)}
NAMES = {"near150": "Τιμή κοντά στον EMA150 (<3%)", "ndx50": "Nasdaq κάτω από EMA50",
         "ndx5": "Nasdaq −2% σε 5 μέρες", "vol": "ATR > 4% της τιμής", "gap": "Χάσμα πτώσης ≥5% (10 μέρες)",
         "any": "Οποιοσδήποτε από τους 5"}


class Flags:
    """Υπολογίζει αν ισχύει κάθε κανόνας σε κάθε μέρα κάθε μετοχής (στο κλείσιμο του σήματος)."""

    def __init__(self, data: dict, market: pd.DataFrame, p: Params):
        self.data, self.p = data, p
        self.mc = market["Close"]
        self._m: dict = {}
        self._s: dict = {}

    def market(self, rule: str, v) -> pd.Series:
        k = (rule, v)
        if k not in self._m:
            c = self.mc
            self._m[k] = (c < _ema(c, int(v))) if rule == "ndx50" else (c / c.shift(5) - 1 < v)
        return self._m[k]

    def stock(self, s: str, rule: str, v) -> pd.Series:
        k = (s, rule, v)
        if k not in self._s:
            df = self.data[s]
            c = df["Close"]
            if rule == "near150":
                f = c / _ema(c, self.p.ema_slow) - 1 < v
            elif rule == "vol":
                h, l = df["High"], df["Low"]
                tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
                f = tr.ewm(alpha=1 / self.p.atr_len, adjust=False).mean() / c > v
            elif rule == "gap":
                f = (df["Open"] / c.shift() - 1 <= v).astype(float).rolling(10, min_periods=1).max() > 0
            else:
                f = self.market(rule, v).reindex(c.index, method="ffill").fillna(False)
            self._s[k] = f.astype(bool)
        return self._s[k]

    def flag(self, s: str, rule: str, level: int = 0) -> pd.Series:
        """level 0 = κεντρική τιμή, 1 = γείτονας χαμηλά, 2 = γείτονας ψηλά."""
        if rule == "any":
            out = None
            for r in RULES:
                f = self.flag(s, r, level)
                out = f if out is None else (out | f)
            return out
        return self.stock(s, rule, RULES[rule][level])

    def mod(self, rule: str, level: int = 0, mult: float = HALF):
        def m(s: str, sg: pd.DataFrame) -> pd.DataFrame:
            f = self.flag(s, rule, level).reindex(sg.index).fillna(False)
            return sg.assign(risk_mult=np.where(f, mult, 1.0))
        return m


def main() -> None:
    p = Params.from_dict(CONFIG["strategy"])
    rk = CONFIG["risk"]
    risk = Risk(rk["risk_per_trade"], rk["max_positions"], rk["max_total_risk"], rk["max_notional"], True)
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
    old = pd.Timestamp("2015-01-01")
    U = {"A": {s: raw[s] for s in uni_a if s in raw},
         "B": {s: raw[s] for s in uni_b if s in raw and raw[s].index[0] <= old}}
    F = Flags({s: df for u in U.values() for s, df in u.items()}, market, p)

    def curves(sig_mod=None) -> dict:
        out = {}
        for label, u, start, end in TESTS:
            res = run(U[u], p, risk, costs, start, end, market, sig_mod=sig_mod, **fl)
            out[label] = {"stats": stats(res), "lr": log_ret(res["equity"]),
                          "invested": float(1 - (res["cash"] / res["equity"]).clip(0, 1).mean())}
        return out

    base = curves()
    same = curves(F.mod("any", 0, 1.0))      # έλεγχος μηχανισμού: πολλαπλασιαστής 1 = ίδιο με το bot
    mech_ok = all(abs(same[t]["stats"]["cagr"] - base[t]["stats"]["cagr"]) < 1e-12 for t, *_ in TESTS)

    # 1) Συμφωνία με τις γνώμες του Claude
    agree = {}
    cache_f = ROOT / "reports" / "research_ai_cache.json"
    if cache_f.exists():
        rows = []
        for k, v in json.loads(cache_f.read_text(encoding="utf-8")).items():
            _, s, d = k.split("|")
            if s in F.data:
                rows.append({"s": s, "d": pd.Timestamp(d), "doubt": v["verdict"] != "go"})
        ai = pd.DataFrame(rows)
        for r in list(RULES) + ["any"]:
            fl_ = np.array([bool(F.flag(x.s, r).get(x.d, False)) for x in ai.itertuples()])
            dbt = ai["doubt"].values
            agree[r] = {"n": int(len(ai)), "flagged": float(fl_.mean()),
                        "doubt_flagged": float(fl_[dbt].mean()) if dbt.any() else None,
                        "go_flagged": float(fl_[~dbt].mean()) if (~dbt).any() else None}

    # 2) Ανά σήμα, σε όλο το ιστορικό
    every = {}
    for u, data in U.items():
        res = run(data, p, every_signal(risk), costs, "2016-01-01", None, market, **fl)
        t = pd.DataFrame([{"s": x["symbol"], "d": data[x["symbol"]].index[data[x["symbol"]].index.get_loc(x["entry_date"]) - 1],
                           "r": x["r"]} for x in res["trades"] if data[x["symbol"]].index.get_loc(x["entry_date"]) > 0])
        every[u] = t
    sig = {}
    for r in list(RULES) + ["any"]:
        sig[r] = {}
        for u, t in every.items():
            f = np.array([bool(F.flag(x.s, r).get(x.d, False)) for x in t.itertuples()])
            sig[r][u] = {"n": int(f.sum()), "share": float(f.mean()),
                         "r_flag": float(t["r"][f].mean()) if f.any() else None,
                         "r_rest": float(t["r"][~f].mean()) if (~f).any() else None}

    # 3) Χαρτοφυλάκιο με ίδιο ρίσκο
    res_tab = {}
    for r in list(RULES) + ["any"]:
        cv = curves(F.mod(r, 0))
        cmp = compare_curves(cv, base, N_BOOT)
        s = sig[r]
        sig_ok = all(s[u]["r_flag"] is not None and s[u]["r_flag"] < s[u]["r_rest"] for u in ("A", "B"))
        verd, ok = verdict(cmp, sig_ok, len(RULES) + 1)
        nb = {}
        if ok:
            for lv, name in ((1, "χαμηλά"), (2, "ψηλά")):
                nb[name] = compare_curves(curves(F.mod(r, lv)), base, N_BOOT)["pooled"]["diff"]
            if not all(v > 0 for v in nb.values()):
                verd, ok = "➖ δεν αποδείχθηκε (δεν κερδίζουν οι γειτονικές τιμές)", False
        res_tab[r] = {"cv": cv, "cmp": cmp, "verdict": verd, "ok": ok, "neighbours": nb}

    md = ["# Έρευνα: απλοί κανόνες από τις αιτιολογίες της AI γνώμης", "",
          f"Δεδομένα έως {market.index[-1]:%d/%m/%Y}. Όταν ισχύει ο κανόνας, το σήμα παίρνει μισό ρίσκο. "
          f"Ίδιοι κανόνες εισόδου, 8 θέσεις, 0,75% ρίσκο, κόστη όπως στο bot. Έλεγχος μηχανισμού: "
          f"{'✅' if mech_ok else '❌'} (πολλαπλασιαστής 1 = ίδιο αποτέλεσμα με το bot).", "",
          "**Κανόνας (γραμμένος πριν τρέξει):** περνά μόνο αν με ίδιο ρίσκο κερδίζει και στα 3 τεστ, με p < 0,05, "
          "χωρίς πτώση μεγαλύτερη κατά 2+ μονάδες, αν τα σήματα του κανόνα έχουν χαμηλότερο μέσο R και στα A και στα B, "
          "και αν κερδίζουν και οι γειτονικές τιμές.", ""]
    if agree:
        n = next(iter(agree.values()))["n"]
        md += [f"## 1. Πόσο μοιάζει κάθε κανόνας με τον Claude ({n} γνώμες)", "",
               "| Κανόνας | Ισχύει σε | …στα «μικρότερα/όχι» του Claude | …στα «πάμε» του Claude |", "|---|---|---|---|"]
        for r, a in agree.items():
            md.append(f"| {NAMES[r]} | {a['flagged']:.0%} | {a['doubt_flagged']:.0%} | {a['go_flagged']:.0%} |")
        md.append("")
    md += ["## 2. Κάθε σήμα σαν να αγοράστηκε (2016–σήμερα)", "",
           "| Κανόνας | A: σήματα με κανόνα | A: μέσο R με / χωρίς | B: σήματα με κανόνα | B: μέσο R με / χωρίς |",
           "|---|---|---|---|---|"]
    for r, s in sig.items():
        md.append(f"| {NAMES[r]} | {s['A']['n']} ({s['A']['share']:.0%}) | {num(s['A']['r_flag'] or 0)} / {num(s['A']['r_rest'] or 0)} "
                  f"| {s['B']['n']} ({s['B']['share']:.0%}) | {num(s['B']['r_flag'] or 0)} / {num(s['B']['r_rest'] or 0)} |")
    md += ["", "## 3. Χαρτοφυλάκιο (μισό ρίσκο στα σήματα του κανόνα)", "",
           "| | " + " | ".join(f"{t}: ανά έτος / πτώση / Sharpe" for t, *_ in TESTS) + " |", "|---|" + "---|" * len(TESTS),
           "| **Σημερινό bot** | " + " | ".join(cell(base[t]["stats"]) for t, *_ in TESTS) + " |", "", PORT_HEAD]
    for r, x in res_tab.items():
        md.append(f"| {NAMES[r]} | " + " | ".join(cell(x['cv'][t]['stats']) for t, *_ in TESTS)
                  + f" | {diff_cells(x['cmp'])} | {x['verdict']} |")
    passed = [r for r, x in res_tab.items() if x["ok"]]
    md += ["", "## Συμπέρασμα", "",
           (f"Περνούν: {', '.join(NAMES[r] for r in passed)}. Πρόταση προς τον χρήστη· τίποτα δεν αλλάζει στο bot "
            "χωρίς ρητή έγκριση.") if passed else
           "Κανένας απλός κανόνας δεν πέρασε. Το bot μένει ως έχει· η AI γνώμη συνεχίζει μόνο ως καταγραφή."]
    out = ROOT / "reports"
    (out / "research_airules.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    summ = {"data_to": f"{market.index[-1]:%Y-%m-%d}", "mechanism_ok": mech_ok, "passed": passed, "agreement": agree,
            "signals": sig, "portfolio": {r: {"verdict": x["verdict"], "neighbours": x["neighbours"],
                                              **{k: x["cmp"][k] for k in ("tests", "pooled", "raw", "dd_ok")}}
                                          for r, x in res_tab.items()}}
    (out / "research_airules.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
