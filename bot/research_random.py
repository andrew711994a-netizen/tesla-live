"""Προσθέτει κάτι το σήμα αγοράς του bot ή αρκεί να αγοράζεις τυχαία μέσα στην ανοδική τάση; ΜΟΝΟ έρευνα.

Το ίδιο backtest (φίλτρο αγοράς, 8 θέσεις, ρίσκο, έξοδοι, κόστη) με τυχαίες μέρες αγοράς. Κάθε μετοχή παίρνει όσα σήματα
δίνει και το bot, σε τυχαίες μέρες όπου ισχύουν οι ίδιοι όροι τάσης:
  R1  μετοχή πάνω από τον EMA150 με EMA50 > EMA150 και αγορά πάνω από το φίλτρο (λείπει μόνο το σήμα)
  R2  μόνο το φίλτρο αγοράς, χωρίς όρο τάσης για τη μετοχή (και χωρίς έξοδο όταν σπάει η τάση)
Θέση του bot = ποσοστό τυχαίων εκδοχών που ξεπερνά. Πάνω από 95% και στα τρία τεστ = το σήμα προσθέτει καθαρά.
Εκτέλεση: python -m bot.research_random → reports/research_random.md
"""

from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .backtest import CONFIG, ROOT, Costs, Risk, fills, num, pct, run, stats
from .research_params import OTHER
from .research_systems import TESTS, snapshot
from .strategy import Params, market_ok

N = {"R1": int(os.environ.get("N_R1", 100)), "R2": int(os.environ.get("N_R2", 50))}
P = Params.from_dict(CONFIG["strategy"])
RK = CONFIG["risk"]
RISK = Risk(RK["risk_per_trade"], RK["max_positions"], RK["max_total_risk"], RK["max_notional"], True)
D: dict = {}


def job(key):
    test, kind, seed = key
    lst, a, z = TESTS[test]
    rng = np.random.default_rng([seed, "R1 R2 bot".split().index(kind)])

    def mod(s, sg):
        ok = D["ok"].reindex(sg.index, method="ffill").fillna(False).to_numpy(bool)
        el = ok & (sg.index >= pd.Timestamp(a)) & (sg.index <= pd.Timestamp(z))
        n = int((sg["long_sig"].to_numpy(bool) & el).sum())
        if kind == "R1":
            el &= ((sg["close"] > sg["ema_s"]) & (sg["ema_f"] > sg["ema_s"])).to_numpy(bool)
        else:
            sg = sg.assign(trend_broken=False)
        new = np.zeros(len(sg), bool)
        idx = np.flatnonzero(el)
        new[rng.choice(idx, min(n, len(idx)), replace=False)] = True
        return sg.assign(long_sig=new)

    res = run(D[lst], P, RISK, Costs(**CONFIG["costs"]), a, z, D["market"], sig_mod=None if kind == "bot" else mod, **fills())
    st = stats(res)
    return key, {"cagr": st["cagr"], "max_dd": st["max_dd"], "sharpe": st["sharpe"], "trades": st["trades"],
                 "r": float(np.mean([t["r"] for t in res["trades"]])) if res["trades"] else 0.0}


def main() -> None:
    snap = snapshot()
    D["market"] = snap[CONFIG["market_symbol"]]
    D["ok"] = market_ok(D["market"], P)
    D["A"], D["B"] = ({s: snap[s] for s in u if s in snap} for u in (list(CONFIG["universe"]), OTHER))
    keys = [(t, "bot", 0) for t in TESTS] + [(t, k, i) for k in N for i in range(N[k]) for t in TESTS]
    with ProcessPoolExecutor(os.cpu_count() or 2, mp_context=mp.get_context("fork")) as ex:
        got = dict(ex.map(job, keys))
    out = ["# Το σήμα του bot απέναντι σε τυχαίες μέρες αγοράς", "", " ".join((__doc__ or "").split("Εκτέλεση")[0].split()), "",
           f"R1: {N['R1']} τυχαίες εκδοχές ανά τεστ, R2: {N['R2']}. Τυχαίο = διάμεσος (5%–95%).", "",
           "| Τεστ | Μέτρο | Bot | R1: τυχαία μέσα στην τάση | Θέση του bot | R2: τυχαία, μόνο φίλτρο αγοράς | Θέση του bot |",
           "|---|---|---|---|---|---|---|"]
    for t in TESTS:
        b = got[(t, "bot", 0)]
        for m, name, f in (("cagr", "ανά έτος", pct), ("sharpe", "Sharpe", num), ("max_dd", "μέγ. πτώση", pct), ("r", "μέσο R", num)):
            cells = []
            for k in N:
                x = np.array([got[(t, k, i)][m] for i in range(N[k])])
                lo, mid, hi = np.percentile(x, [5, 50, 95])
                cells += [f"{f(mid)} ({f(lo)} – {f(hi)})", f"{(x < b[m]).mean() * 100:.0f}%"]
            out.append(f"| {t} | {name} | {f(b[m])} | " + " | ".join(cells) + " |")
    (ROOT / "reports" / "research_random.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
