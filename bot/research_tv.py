"""Έρευνα: δημοφιλείς δείκτες του TradingView που δεν είχαμε δοκιμάσει.

(MACD και ADX δοκιμάστηκαν ήδη στο bot/research_params.py χωρίς επιτυχία, οπότε δεν ξαναμπαίνουν.)
Τρία φίλτρα (το σήμα του bot κρατιέται μόνο αν ισχύει ο δείκτης) και μία έξοδος:
  supertrend  Supertrend (ATR 10, ×3) σε ανοδική κατεύθυνση                             γείτονες ×2,5 / ×3,5
  squeeze     «Συμπίεση» (Bollinger 20,2 μέσα στα Keltner 20,1,5) τις τελευταίες 10 μέρες
              (η ιδέα του Squeeze Momentum του LazyBear)                                γείτονες 5 / 20 μέρες
  rs          Σχετική δύναμη: η μετοχή ανέβηκε περισσότερο από τον Nasdaq-100 στους 3 μήνες
                                                                                        γείτονες 2 / 6 μήνες
  ichimoku    Τιμή πάνω από το «σύννεφο» Ichimoku (9, 26, 52)                          γείτονες (7,22,44) / (11,30,60)
  chandelier  Chandelier stop: το stop ανεβαίνει στο υψηλότερο υψηλό 22 ημερών − 3×ATR22
              (ο στόχος 3×ATR μένει)                                                   γείτονες ×2,5 / ×3,5
  chand_nt    Chandelier stop χωρίς στόχο                                              γείτονες ×2,5 / ×3,5

Κανόνας απόφασης όπως στο bot/research_edge.py (γραμμένος πριν τρέξει): α) με ίδιο ρίσκο κερδίζει και στα τρία τεστ,
β) p < 0,05 στα A και B μαζί, γ) πτώση όχι πάνω από 2 μονάδες χειρότερη, δ) ανά σήμα: για τα φίλτρα, τα σήματα που
κόβει έχουν χαμηλότερο μέσο R από όσα κρατά· για τις εξόδους, μεγαλύτερο μέσο R ανά σήμα· χωριστά στα A και στα B,
ε) και οι δύο γειτονικές τιμές κερδίζουν (A και B μαζί). Με 6 δοκιμές σημειώνεται και το αυστηρό όριο p < 0,05 / 6.

Δεν αλλάζει τίποτα στο bot. Εκτέλεση: python -m bot.research_tv → reports/research_tv.md και .json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import CONFIG, Costs, Risk, every_signal, fills, num, run, stats
from .data import load_all
from .research_edge import N_BOOT, PORT_HEAD, TESTS, cell, compare_curves, diff_cells, log_ret, verdict
from .research_params import OTHER
from .strategy import Params, _ema, _rma

ROOT = Path(__file__).resolve().parent.parent


def atr(df: pd.DataFrame, n: int) -> pd.Series:
    c, h, l = df["Close"], df["High"], df["Low"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return _rma(tr, n)


def supertrend_up(df: pd.DataFrame, n: int = 10, mult: float = 3.0) -> pd.Series:
    h, l, c = df["High"].values, df["Low"].values, df["Close"].values
    a = atr(df, n).values
    mid = (h + l) / 2
    ub, lb = mid + mult * a, mid - mult * a
    up = np.zeros(len(c), dtype=bool)
    fu, fl = ub.copy(), lb.copy()
    for i in range(1, len(c)):
        if np.isnan(a[i]):
            continue
        fu[i] = ub[i] if (np.isnan(fu[i - 1]) or ub[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (np.isnan(fl[i - 1]) or lb[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        if up[i - 1]:
            up[i] = not c[i] < fl[i]
        else:
            up[i] = c[i] > fu[i]
    return pd.Series(up, index=df.index)


def squeeze_recent(df: pd.DataFrame, days: int = 10) -> pd.Series:
    c = df["Close"]
    m, sd = c.rolling(20).mean(), c.rolling(20).std()
    k = atr(df, 20) * 1.5
    sq = ((m + 2 * sd) < (m + k)) & ((m - 2 * sd) > (m - k))
    return sq.astype(float).rolling(days, min_periods=1).max() > 0


def ichimoku_above(df: pd.DataFrame, t: int = 9, k: int = 26, s: int = 52) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    tenkan = (h.rolling(t).max() + l.rolling(t).min()) / 2
    kijun = (h.rolling(k).max() + l.rolling(k).min()) / 2
    a = ((tenkan + kijun) / 2).shift(k)
    b = ((h.rolling(s).max() + l.rolling(s).min()) / 2).shift(k)
    return (c > pd.concat([a, b], axis=1).max(axis=1)).fillna(False)


def chandelier(df: pd.DataFrame, mult: float = 3.0, n: int = 22) -> pd.Series:
    return df["High"].rolling(n).max() - mult * atr(df, n)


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
    data = {s: df for u in U.values() for s, df in u.items()}
    mret = {n: market["Close"] / market["Close"].shift(n) - 1 for n in (42, 63, 126)}

    # δοκιμή → (όνομα, είδος, [κεντρική, γείτονας 1, γείτονας 2], αλλαγή παραμέτρων)
    tests = {
        "supertrend": ("Supertrend ανοδικό (ATR 10 ×3)", "filter",
                       [lambda df, m=m: supertrend_up(df, 10, m) for m in (3.0, 2.5, 3.5)], {}),
        "squeeze": ("Συμπίεση Bollinger/Keltner τις τελευταίες 10 μέρες", "filter",
                    [lambda df, d=d: squeeze_recent(df, d) for d in (10, 5, 20)], {}),
        "rs": ("Δυνατότερη από τον Nasdaq-100 στους 3 μήνες", "filter",
               [lambda df, n=n: ((df["Close"] / df["Close"].shift(n) - 1)
                                 > mret[n].reindex(df.index, method="ffill")).fillna(False) for n in (63, 42, 126)], {}),
        "ichimoku": ("Πάνω από το σύννεφο Ichimoku", "filter",
                     [lambda df, a=a: ichimoku_above(df, *a) for a in ((9, 26, 52), (7, 22, 44), (11, 30, 60))], {}),
        "chandelier": ("Chandelier stop (22 μέρες, 3×ATR), με στόχο", "exit",
                       [lambda df, m=m: chandelier(df, m) for m in (3.0, 2.5, 3.5)], {}),
        "chand_nt": ("Chandelier stop (22 μέρες, 3×ATR), χωρίς στόχο", "exit",
                     [lambda df, m=m: chandelier(df, m) for m in (3.0, 2.5, 3.5)], {"tp_atr": 99.0}),
    }
    cache: dict = {}

    def feat(key: str, lv: int, s: str) -> pd.Series:
        k = (key, lv, s)
        if k not in cache:
            cache[k] = tests[key][2][lv](data[s])
        return cache[k]

    def mod(key: str, lv: int):
        kind = tests[key][1]

        def m(s: str, sg: pd.DataFrame) -> pd.DataFrame:
            f = feat(key, lv, s).reindex(sg.index)
            if kind == "filter":
                return sg.assign(long_sig=sg["long_sig"] & f.fillna(False).astype(bool))
            return sg.assign(trail=f)
        return m

    def pp(key: str) -> Params:
        from dataclasses import replace
        return replace(p, **tests[key][3])

    def curves(pr: Params, sig_mod=None) -> dict:
        out = {}
        for label, u, start, end in TESTS:
            res = run(U[u], pr, risk, costs, start, end, market, sig_mod=sig_mod, **fl)
            out[label] = {"stats": stats(res), "lr": log_ret(res["equity"]),
                          "invested": float(1 - (res["cash"] / res["equity"]).clip(0, 1).mean())}
        return out

    def every(u: str, pr: Params, sig_mod=None) -> pd.DataFrame:
        res = run(U[u], pr, every_signal(risk), costs, "2016-01-01", None, market, sig_mod=sig_mod, **fl)
        rows = []
        for x in res["trades"]:
            ix = U[u][x["symbol"]].index
            k = ix.get_loc(x["entry_date"])
            if k > 0:
                rows.append({"s": x["symbol"], "d": ix[k - 1], "r": x["r"]})
        return pd.DataFrame(rows)

    base = curves(p)
    base_every = {u: every(u, p) for u in U}
    same = curves(p, lambda s, sg: sg.assign(trail=np.nan))   # έλεγχος μηχανισμού: κενό trail = ίδιο με το bot
    mech_ok = all(abs(same[t]["stats"]["cagr"] - base[t]["stats"]["cagr"]) < 1e-12 for t, *_ in TESTS)

    res_tab, sig = {}, {}
    for key, (name, kind, _, _) in tests.items():
        sig[key] = {}
        for u in U:
            b = base_every[u]
            if kind == "filter":
                keep = np.array([bool(feat(key, 0, x.s).get(x.d, False)) for x in b.itertuples()])
                sig[key][u] = {"kept": int(keep.sum()), "cut": int((~keep).sum()),
                               "r_kept": float(b["r"][keep].mean()) if keep.any() else None,
                               "r_cut": float(b["r"][~keep].mean()) if (~keep).any() else None}
            else:
                v = every(u, pp(key), mod(key, 0))
                sig[key][u] = {"n": int(len(v)), "r_new": float(v["r"].mean()), "r_base": float(b["r"].mean())}
        if kind == "filter":
            sig_ok = all(sig[key][u]["r_cut"] is not None and sig[key][u]["r_cut"] < sig[key][u]["r_kept"] for u in U)
        else:
            sig_ok = all(sig[key][u]["r_new"] > sig[key][u]["r_base"] for u in U)
        cv = curves(pp(key), mod(key, 0))
        cmp = compare_curves(cv, base, N_BOOT)
        verd, ok = verdict(cmp, sig_ok, len(tests))
        nb = {}
        if ok:
            for lv in (1, 2):
                nb[lv] = compare_curves(curves(pp(key), mod(key, lv)), base, N_BOOT)["pooled"]["diff"]
            if not all(v > 0 for v in nb.values()):
                verd, ok = "➖ δεν αποδείχθηκε (δεν κερδίζουν οι γειτονικές τιμές)", False
        res_tab[key] = {"cv": cv, "cmp": cmp, "verdict": verd, "ok": ok, "neighbours": nb}
        print(key, verd)

    md = ["# Έρευνα: δημοφιλείς δείκτες του TradingView", "",
          f"Δεδομένα έως {market.index[-1]:%d/%m/%Y}. Ίδιοι κανόνες εισόδου, 8 θέσεις, 0,75% ρίσκο, κόστη όπως στο bot. "
          f"MACD και ADX είχαν ήδη δοκιμαστεί (reports/research_params.md). Έλεγχος μηχανισμού: {'✅' if mech_ok else '❌'}.", "",
          "**Κανόνας (γραμμένος πριν τρέξει):** περνά μόνο αν με ίδιο ρίσκο κερδίζει και στα 3 τεστ, με p < 0,05, χωρίς "
          "πτώση μεγαλύτερη κατά 2+ μονάδες, αν συμφωνεί η μέτρηση ανά σήμα στα A και στα B, και αν κερδίζουν και οι "
          "γειτονικές τιμές.", "",
          "## Ανά σήμα (κάθε σήμα σαν να αγοράστηκε, 2016–σήμερα)", "",
          "| Δείκτης | A | B |", "|---|---|---|"]
    for key, (name, kind, _, _) in tests.items():
        cells = []
        for u in ("A", "B"):
            x = sig[key][u]
            if kind == "filter":
                cells.append(f"κρατά {x['kept']} (μέσο R {num(x['r_kept'] or 0)}) · κόβει {x['cut']} (μέσο R {num(x['r_cut'] or 0)})")
            else:
                cells.append(f"μέσο R {num(x['r_new'])} αντί για {num(x['r_base'])}")
        md.append(f"| {name} | {cells[0]} | {cells[1]} |")
    md += ["", "## Χαρτοφυλάκιο", "",
           "| | " + " | ".join(f"{t}: ανά έτος / πτώση / Sharpe" for t, *_ in TESTS) + " |", "|---|" + "---|" * len(TESTS),
           "| **Σημερινό bot** | " + " | ".join(cell(base[t]["stats"]) for t, *_ in TESTS) + " |", "", PORT_HEAD]
    for key, x in res_tab.items():
        md.append(f"| {tests[key][0]} | " + " | ".join(cell(x['cv'][t]['stats']) for t, *_ in TESTS)
                  + f" | {diff_cells(x['cmp'])} | {x['verdict']} |")
    passed = [k for k, x in res_tab.items() if x["ok"]]
    md += ["", "## Συμπέρασμα", "",
           (f"Περνούν: {', '.join(tests[k][0] for k in passed)}. Πρόταση προς τον χρήστη· τίποτα δεν αλλάζει στο bot "
            "χωρίς ρητή έγκριση.") if passed else "Κανένας δείκτης δεν πέρασε. Το bot μένει ως έχει."]
    out = ROOT / "reports"
    (out / "research_tv.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    summ = {"data_to": f"{market.index[-1]:%Y-%m-%d}", "mechanism_ok": mech_ok, "passed": passed, "signals": sig,
            "portfolio": {k: {"verdict": x["verdict"], "neighbours": x["neighbours"],
                              **{kk: x["cmp"][kk] for kk in ("tests", "pooled", "raw", "dd_ok")}}
                          for k, x in res_tab.items()}}
    (out / "research_tv.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
