"""Έρευνα: υπάρχει καλύτερο σύστημα από το σημερινό bot;

Το πρωτόκολλο (υποψήφιοι, ρυθμίσεις, τεστ, κανόνας) γράφτηκε στις 21/12/2026 ΠΡΙΝ από οποιοδήποτε αποτέλεσμα.
Πέντε υποψήφιοι:
  C1 Ήρεμες μετοχές με ορμή, μηνιαία (10 θέσεις)     C2 Κάθε μετοχή έχει τη δική της θέση όσο είναι πάνω από τον
  C3 Το σημερινό bot, με τα αδιάθετα σε SPY             μέσο 10 μηνών
  C4 SPY με μέγεθος ανάλογα με τις διακυμάνσεις      C5 Αγορά και κράτηση του momentum ETF MTUM
Τεστ: T1 = οι 49 μετοχές 2016–21, T2 = οι ίδιες 2022–σήμερα, T3 = 60 άλλες μετοχές 2016–σήμερα.
Σύγκριση με ίδιο ρίσκο (ίδιες ημερήσιες διακυμάνσεις) με το bot ΚΑΙ με αγορά και κράτηση QQQ. «Περνά» μόνο όποιος:
  1–2 κερδίζει και τα δύο σε όλα τα τεστ · 3 p με διόρθωση Holm για 5 υποψηφίους · 4 πτώση όχι πάνω από 2 μονάδες
  χειρότερη από του bot · 5 κερδίζουν και οι δύο γειτονικές ρυθμίσεις · 6 κερδίζει τον απλό μάρτυρά του ·
  7 περνά τους ελέγχους για λάθη και τύχη (τυχαία επιλογή, μία μέρα καθυστέρηση, άλλες μέρες του μήνα).
Δεν αλλάζει τίποτα στο bot.

Εκτέλεση:  python -m bot.research_systems   (SNAPSHOT=αρχείο.pkl για έτοιμα δεδομένα)
"""

from __future__ import annotations

import hashlib
import json
import os
import multiprocessing as mp
from bisect import insort
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import CONFIG, Costs, Risk, fills, num, pct, run
from .research_params import OTHER
from .strategy import Params

ROOT = Path(__file__).resolve().parent.parent
END = pd.Timestamp("2026-12-18")
TESTS = {"T1": ("A", "2016-01-01", "2021-12-31"), "T2": ("A", "2022-01-01", "2026-12-18"),
         "T3": ("B", "2016-01-01", "2026-12-18")}
SIDE, FEE, SEED = 0.0007, 0.007, 20261221
N_RANDOM, N_NULL = int(os.environ.get("N_RANDOM", 500)), int(os.environ.get("N_NULL", 200))   # λιγότερα μόνο για δοκιμή του κώδικα
ETFS = ["SPY", "QQQ", "MTUM", "SPMO"]
NAMES = {"C1": "Ήρεμες μετοχές με ορμή (μηνιαία)", "C2": "Κάθε μετοχή όσο είναι πάνω από τον μέσο 10 μηνών",
         "C3": "Το bot, με τα αδιάθετα σε SPY", "C4": "SPY με μέγεθος κατά τις διακυμάνσεις",
         "C5": "Αγορά και κράτηση MTUM"}


# ───────────── Δεδομένα ─────────────
def snapshot() -> dict[str, pd.DataFrame]:
    f = os.environ.get("SNAPSHOT", "")
    if f and Path(f).exists():
        return pd.read_pickle(f)
    from .data import daily
    out = {}
    for s in list(CONFIG["universe"]) + OTHER + ETFS + [CONFIG["market_symbol"]]:
        try:
            df = daily(s, start="1993-01-01" if s == "SPY" else "2012-01-01")
            out[s] = df[df.index <= END]
        except Exception as e:
            print(f"⚠️ {s}: {e}")
    if f:
        pd.to_pickle(out, f)
    return out


class Panel:
    """Πίνακες μέρα × μετοχή στις συνεδριάσεις του SPY."""

    def __init__(self, data: dict[str, pd.DataFrame], cal: pd.DatetimeIndex):
        self.names, self.cal = list(data), cal
        c = pd.DataFrame({s: d["Close"] for s, d in data.items()}).reindex(cal)
        o = pd.DataFrame({s: d["Open"] for s, d in data.items()}).reindex(cal)
        self.bar = (c.notna() & o.notna()).to_numpy()
        self.C = c.ffill().to_numpy(float)
        self.O = o.where(c.notna()).to_numpy(float)
        self.cnt = np.cumsum(self.bar, axis=0)

    def i(self, day) -> int:
        return int(self.cal.searchsorted(pd.Timestamp(day)))


# ───────────── Προσομοίωση ─────────────
def simulate(P: Panel, sigs, policy, start, end, side=SIDE, fee=FEE, delay=0, drag=0.0, cash_rate=0.0,
             check=False) -> dict:
    """sigs: μέρες σήματος (κλείσιμο). policy(k, i, w) → βάρος-στόχος ανά μετοχή (NaN = άφησέ το όπως είναι).
    Η εντολή εκτελείται στο άνοιγμα της μέρας i+1+delay. drag: ετήσια επιβάρυνση πάνω στην αξία των θέσεων."""
    i0, i1 = P.i(start), int(P.cal.searchsorted(pd.Timestamp(end), side="right")) - 1
    n = len(P.names)
    q, avg, cash = np.zeros(n), np.zeros(n), 10_000.0
    eq, inv = np.empty(i1 - i0 + 1), np.empty(i1 - i0 + 1)
    first = max((k for k, s in enumerate(sigs) if s < i0), default=None)
    todo = [] if first is None else [(i0, first)]
    todo += [(s + 1 + delay, k) for k, s in enumerate(sigs) if i0 <= s and i0 < s + 1 + delay <= i1]
    pend, prev, bought, trades = {}, i0, 0.0, 0

    def mark(a: int, b: int):   # αποτίμηση των ημερών [a, b)
        nonlocal cash
        if b <= a:
            return
        v = P.C[a:b][:, q > 0] @ q[q > 0] if (q > 0).any() else np.zeros(b - a)
        extra = np.cumsum(cash * cash_rate / 252 - v * drag / 252) if drag or cash_rate else 0.0
        eq[a - i0:b - i0] = cash + v + extra
        inv[a - i0:b - i0] = v
        if drag or cash_rate:
            cash += float(extra[-1])

    while todo:
        e, k = todo.pop(0)
        mark(prev, e)
        prev = e
        if k is not None:
            s = sigs[k]
            v = np.where(q > 0, q * np.nan_to_num(P.C[s]), 0.0)
            tgt = policy(k, s, v / (cash + v.sum()))
            pend = {j: tgt[j] for j in np.flatnonzero(~np.isnan(tgt))}
        px = np.where(P.bar[e], P.O[e], np.nan)
        val = cash + float(np.where(q > 0, q * np.where(P.bar[e], np.nan_to_num(P.O[e]), np.nan_to_num(P.C[e - 1])), 0.0).sum())
        dq = np.zeros(n)
        for j in [j for j in pend if P.bar[e, j]]:
            dq[j] = pend.pop(j) * val / px[j] - q[j]
        sell, buy = dq < 0, dq > 0
        if sell.any():
            cash += float((-dq[sell] * px[sell] * (1 - side) - fee * np.abs(dq[sell] * (px[sell] - avg[sell]))).sum())
            q[sell] = np.where(q[sell] + dq[sell] < 1e-9, 0.0, q[sell] + dq[sell])
        if buy.any():
            cost = float((dq[buy] * px[buy]).sum()) * (1 + side)
            f = min(1.0, max(cash, 0.0) / cost)
            add = dq[buy] * f
            avg[buy] = (q[buy] * avg[buy] + add * px[buy]) / (q[buy] + add + 1e-300)
            q[buy] += add
            cash -= cost * f
            bought += cost * f / val
        trades += int(sell.sum() + buy.sum())
        if check:
            assert cash > -0.01 and (q >= 0).all(), (P.cal[e], cash)
        if pend and e < i1:
            insort(todo, (e + 1, None), key=lambda x: x[0])
    mark(prev, i1 + 1)
    h = q > 0
    p = P.C[i1]
    eq[-1] = cash + float((q[h] * p[h] * (1 - side) - fee * np.abs(q[h] * (p[h] - avg[h]))).sum())
    yrs = (i1 - i0 + 1) / 252
    return {"eq": pd.Series(eq, index=P.cal[i0:i1 + 1]), "exp": float((inv / eq).mean()), "turn": bought / yrs,
            "trades": trades}


def month_ends(cal: pd.DatetimeIndex, offset: int = 0) -> list[int]:
    m = cal.year * 12 + cal.month
    ends = np.flatnonzero(np.diff(m) != 0) + offset
    return [int(x) for x in ends if x < len(cal)]


def calm_mom(P: Panel, vol_n=756, mom_n=252, offset=0, pick=None):
    sigs = month_ends(P.cal, offset)
    lr = np.diff(np.log(P.C), axis=0, prepend=np.nan)
    info = []
    for i in sigs:
        ok = P.bar[i] & (P.cnt[i] >= 757) if i >= 757 else np.zeros(len(P.names), bool)
        if ok.sum() < 20:
            info.append(None)
            continue
        vol = np.where(ok, np.nanstd(lr[i - vol_n + 1:i + 1], axis=0, ddof=1), np.inf)
        calm = np.lexsort((P.names, vol))[:ok.sum() // 2]
        mom = P.C[i - 21, calm] / P.C[i - mom_n, calm] - 1
        info.append(calm[np.lexsort((np.array(P.names)[calm], -mom))])

    def policy(k, i, w):
        out = np.where(w > 0, 0.0, np.nan)
        order = info[k]
        if order is None:
            return out
        if pick is None:
            keep = [j for j in order[:15] if w[j] > 0]
            new = [j for j in order if j not in keep][:10 - len(keep)]
        else:
            keep, new = pick(k, order, w)
        for j in keep:
            out[j] = 0.10 if not 0.067 <= w[j] <= 0.15 else np.nan
        out[new] = 0.10
        return out
    return sigs, policy, info


def trend_slots(P: Panel, months=10, offset=0, shift=None, always=False):
    sigs = month_ends(P.cal, offset)
    M = np.array([np.where(P.cnt[i] > 0, P.C[i], np.nan) for i in sigs])
    sma = pd.DataFrame(M).rolling(months).mean().to_numpy()
    valid = pd.DataFrame(M).rolling(10).count().to_numpy() >= 10
    on = np.where(np.isnan(sma), False, M > sma)
    if shift is not None:
        a = max(months, 12)
        for j in range(on.shape[1]):
            on[a:, j] = np.roll(on[a:, j], shift[j])
    if always:
        on = np.ones_like(on)

    def policy(k, i, w):
        slot = 1 / max(int(valid[k].sum()), 1)
        go = on[k] & valid[k]
        lo, hi = (1.0, 1.0) if always else (0.67, 1.5)
        return np.where(go, np.where((w > 0) & (w >= lo * slot) & (w <= hi * slot), np.nan, slot),
                        np.where(w > 0, 0.0, np.nan))
    return sigs, policy, on


def vol_spy(P: Panel, target=0.15, n=20, roll=0, const=None):
    r = np.diff(np.log(P.C[:, 0]), prepend=np.nan)
    w_ = np.minimum(1.0, target / (pd.Series(r).rolling(n).std().to_numpy() * np.sqrt(252)))
    w_ = np.nan_to_num(w_, nan=0.0)
    if roll:
        w_[n + 1:] = np.roll(w_[n + 1:], roll)
    if const is not None:
        w_[:] = const

    def policy(k, i, w):
        t = w_[i]
        go = abs(t - w[0]) > 0.10 or (t == 1 and w[0] < 0.95) or (const is not None and w[0] == 0)
        return np.array([t if go else np.nan])
    return list(range(n + 1, len(P.cal))), policy


def hold(P: Panel, weights: list[float], yearly=False):
    w_ = np.array(weights, float)
    y = P.cal.year
    sigs = [int(x) for x in np.flatnonzero(np.diff(y) != 0)]

    def policy(k, i, w):
        return w_.copy() if yearly or not (w > 0).any() else np.full(len(w_), np.nan)
    return sigs, policy


# ───────────── Σύγκριση ─────────────
def excess(c: pd.Series, b: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Λογαριθμική διαφορά με ίδιες διακυμάνσεις: η πιο νευρική σειρά μικραίνει (ποτέ δανεισμός)."""
    r = pd.concat([c.pct_change(), b.pct_change()], axis=1, join="inner").dropna()
    a, z = r.iloc[:, 0], r.iloc[:, 1]
    sa, sz = a.std(), z.std()
    a, z = a * min(1.0, sz / sa), z * min(1.0, sa / sz)
    return np.log1p(a) - np.log1p(z), a, z


def boot_p(d: np.ndarray, n=10_000) -> float:
    """Μονόπλευρο p, το μεγαλύτερο από κομμάτια 21 και 63 συνεδριάσεων."""
    ps = []
    for b in (21, 63):
        rng = np.random.default_rng(SEED)
        m, k = len(d), int(np.ceil(len(d) / b))
        cs = np.concatenate([[0.0], np.cumsum(np.concatenate([d, d[:b]]))])
        st = rng.integers(0, m, size=(n, k))
        sums = (cs[st + b] - cs[st]).sum(axis=1)
        ps.append((1 + (sums <= 0).sum()) / (n + 1))
    return float(max(ps))


def pool(ds: dict[str, pd.Series]) -> pd.Series:
    a = pd.concat([ds["T1"], ds["T2"]])
    return pd.concat([a, ds["T3"]], axis=1, sort=True).mean(axis=1)


def dd(r: pd.Series) -> float:
    e = (1 + r).cumprod()
    return float((e / np.maximum(e.cummax(), 1.0) - 1).min())


def desc(eq: pd.Series) -> dict:
    r = eq.pct_change().dropna()
    y = (eq.index[-1] - eq.index[0]).days / 365.25
    e = eq / 10_000
    return {"cagr": float(e.iloc[-1] ** (1 / y) - 1), "dd": float((e / np.maximum(e.cummax(), 1.0) - 1).min()),
            "sharpe": float(r.mean() / r.std() * np.sqrt(252)), "vol": float(r.std() * np.sqrt(252)),
            "worst12": float((eq / eq.shift(252) - 1).min()),
            "years": {int(k): float(v) for k, v in (eq.groupby(eq.index.year).last() / eq.groupby(eq.index.year).last()
                                                    .shift(1).fillna(10_000) - 1).items()}}


class Study:
    def __init__(self, data: dict[str, pd.DataFrame]):
        self.data, self.cache = data, {}
        cal = data["SPY"].index[data["SPY"].index >= "2012-01-01"]
        self.A = {s: data[s] for s in CONFIG["universe"] if s in data}
        self.B = {s: data[s] for s in OTHER if s in data and s not in self.A and data[s].index[0] <= pd.Timestamp("2015-01-01")}
        self.lists = {"A": Panel(self.A, cal), "B": Panel(self.B, cal)}
        self.etf = {s: Panel({s: data[s]}, cal) for s in ETFS if s in data}
        self.p = Params.from_dict(CONFIG["strategy"])
        rk = CONFIG["risk"]
        self.risk = Risk(rk["risk_per_trade"], rk["max_positions"], rk["max_total_risk"], rk["max_notional"], True)
        self.costs = replace(Costs(**CONFIG["costs"]), fx_on_pnl=FEE)
        self.cut = lambda d: d[d.index >= "2014-01-01"]
        self.mk = self.cut(data[CONFIG["market_symbol"]])

    def bot(self, lst: str, start, end, cap=None, side=None) -> tuple[pd.Series, float]:
        if (key := (lst, start, end, cap, side)) in self.cache:
            return self.cache[key]
        d = {s: self.cut(x) for s, x in (self.A if lst == "A" else self.B).items()}
        cst = replace(self.costs, per_side=side) if side else self.costs
        r = run(d, self.p, self.risk, cst, start, end, self.mk, **fills(),
                sleeve=None if cap is None else (self.cut(self.data["SPY"]), cap))
        self.cache[key] = (r["equity"], r["sleeve_w"])
        return self.cache[key]

    def warm(self, variants: list[tuple]) -> None:
        """Τα backtest του bot παράλληλα (το καθένα κρατά μερικά δευτερόλεπτα)."""
        global ST
        ST = self
        keys = [(*TESTS[t], c, s) for t in TESTS for c, s in variants]
        with ProcessPoolExecutor(os.cpu_count() or 2, mp_context=mp.get_context("fork")) as ex:
            self.cache |= dict(zip(keys, ex.map(bot_job, keys)))

    def series(self, make, panels: dict | Panel, **kw) -> dict[str, dict]:
        out = {}
        for t, (lst, a, b) in TESTS.items():
            P = panels[lst] if isinstance(panels, dict) else panels
            sigs, pol = make(P)[:2]
            out[t] = simulate(P, sigs, pol, a, b, **kw)
        return out

    def against(self, c: dict[str, pd.Series], bench: dict[str, pd.Series]) -> dict:
        ds = {t: excess(c[t], bench[t])[0] for t in TESTS}
        po = pool(ds)
        return {"each": {t: float(d.mean() * 252) for t, d in ds.items()}, "pooled": float(po.mean() * 252), "_d": po}


def spy_long(data) -> Panel:
    return Panel({"SPY": data["SPY"]}, data["SPY"].index)


def null_universe(seed: int, P: Panel) -> tuple[Panel, Panel]:
    """Τυχαίες τιμές με πραγματικές διακυμάνσεις και συσχετίσεις αλλά μηδενική αναμενόμενη απόδοση."""
    rng = np.random.default_rng(SEED + seed)
    lr = np.diff(np.log(P.C[-1500:]), axis=0)
    cov = np.cov(lr[~np.isnan(lr).any(axis=1)].T)
    L = np.linalg.cholesky(cov + np.eye(len(cov)) * 1e-10)
    m, var = len(P.cal), np.diag(cov)
    n1, n2 = rng.standard_normal((m, len(cov))) @ L.T, rng.standard_normal((m, len(cov))) @ L.T
    a, b = np.sqrt(0.35), np.sqrt(0.65)
    night, day = a * n1 - 0.35 * var / 2, b * n2 - 0.65 * var / 2
    lc = np.cumsum(night + day, axis=0)
    out = object.__new__(Panel)
    out.names, out.cal, out.C, out.O = P.names, P.cal, 100 * np.exp(lc), 100 * np.exp(lc - day)
    out.bar = np.ones_like(out.C, bool)
    out.cnt = np.cumsum(out.bar, axis=0)
    one = object.__new__(Panel)
    one.names, one.cal, one.C, one.O, one.bar, one.cnt = ["X"], P.cal, out.C[:, :1], out.O[:, :1], out.bar[:, :1], out.cnt[:, :1]
    return out, one


def null_job(args):
    seed, P = args
    U, X = null_universe(seed, P)
    res = []
    for mk, Q in ((calm_mom, U), (trend_slots, U), (vol_spy, X)):
        s, pol = mk(Q)[:2]
        res += [simulate(Q, s, pol, "2016-01-01", END, side=a, fee=b)["eq"].iloc[-1] / 1e4 - 1 for a, b in ((0, 0), (SIDE, FEE))]
    return res


ST: Study | None = None


def bot_job(key):
    return ST.bot(*key)


def rand_job(args):
    """Μία τυχαία εκδοχή (C1, C2, C4) → ετήσιο πλεονέκτημα έναντι QQQ με ίδιο ρίσκο."""
    which, seed, qqq, swaps = args
    rng = np.random.default_rng(SEED * 7 + seed)
    if which == "C1":
        def make(P):
            lst = "A" if P is ST.lists["A"] else "B"

            def pick(k, order, w):
                held = [j for j in order if w[j] > 0]
                rng.shuffle(held)
                keep = held[:max(0, 10 - swaps[lst][k])]
                rest = [j for j in order if j not in keep]
                return keep, list(rng.choice(rest, size=min(10 - len(keep), len(rest)), replace=False))
            return calm_mom(P, pick=pick)
        s = ST.series(make, ST.lists)
    elif which == "C2":
        s = ST.series(lambda P: trend_slots(P, shift=rng.integers(1, 120, size=len(P.names))), ST.lists)
    else:
        k = int(rng.integers(60, 3000))
        s = ST.series(lambda P: vol_spy(P, roll=k), ST.etf["SPY"])
    return ST.against({t: x["eq"] for t, x in s.items()}, qqq)["pooled"]


def main() -> None:
    global ST
    data = snapshot()
    ST = st = Study(data)
    h = hashlib.sha256("".join(f"{s}{len(d)}{d['Close'].sum():.4f}" for s, d in sorted(data.items())).encode()).hexdigest()[:16]
    A, B, E = st.lists["A"], st.lists["B"], st.etf
    checks: list[tuple[str, bool, str]] = []

    # ── Σημεία αναφοράς
    st.warm([(None, None), (0.0, None), (0.5, None), (0.3, None), (0.7, None), (0.5, 0.002)])
    bot, cand, info = {}, {}, {}
    for t, (lst, a, b) in TESTS.items():
        bot[t] = st.bot(lst, a, b)[0]
    one = lambda P: hold(P, [0.98])
    qqq = {t: x["eq"] for t, x in st.series(one, E["QQQ"]).items()}
    spy = {t: x["eq"] for t, x in st.series(one, E["SPY"]).items()}
    bench = {"bot": bot, "qqq": qqq}

    # ── Υποψήφιοι και γειτονικές ρυθμίσεις
    makers = {
        "C1": (st.lists, [calm_mom, lambda P: calm_mom(P, vol_n=252), lambda P: calm_mom(P, mom_n=126)]),
        "C2": (st.lists, [trend_slots, lambda P: trend_slots(P, 8), lambda P: trend_slots(P, 12)]),
        "C4": (E["SPY"], [vol_spy, lambda P: vol_spy(P, 0.12), lambda P: vol_spy(P, 0.15, 60)]),
    }
    runs: dict[str, list[dict[str, dict]]] = {}
    for c, (pan, mk) in makers.items():
        runs[c] = [st.series(m, pan, check=True) for m in mk]
    runs["C3"] = []
    for cap in (0.5, 0.3, 0.7):
        x = {t: st.bot(l, a, b, cap) for t, (l, a, b) in TESTS.items()}
        runs["C3"].append({t: {"eq": v[0], "exp": v[1], "turn": float("nan"), "trades": 0} for t, v in x.items()})
    two = Panel({"MTUM": data["MTUM"], "SPY": data["SPY"]}, A.cal)
    runs["C5"] = [st.series(one, E["MTUM"]), st.series(one, E["SPMO"]),
                  st.series(lambda P: hold(P, [0.49, 0.49], True), two)]
    eqs = {c: [{t: x["eq"] for t, x in r.items()} for r in rs] for c, rs in runs.items()}

    # ── Έλεγχοι για λάθη
    zero = {t: st.bot(l, a, b, 0.0)[0] for t, (l, a, b) in TESTS.items()}
    checks.append(("C3 με 0% SPY = το bot", all(np.allclose(zero[t].iloc[:-1], bot[t].iloc[:-1]) for t in TESTS), ""))
    full = st.series(lambda P: vol_spy(P, const=0.98), E["SPY"])
    checks.append(("C4 με σταθερό βάρος = κράτηση SPY", all(abs(full[t]["eq"].iloc[-1] / spy[t].iloc[-1] - 1) < 0.01 for t in TESTS), ""))
    rng = np.random.default_rng(SEED)
    same, me = True, month_ends(A.cal)
    for i in rng.choice(np.arange(1000, len(A.cal) - 1), 50, replace=False):
        cutP = Panel({s: d[d.index <= A.cal[i]] for s, d in st.A.items()}, A.cal[:i + 1])
        k = len(month_ends(cutP.cal)) - 1
        x, y = calm_mom(cutP)[2][k], calm_mom(A)[2][k]
        same &= bool(np.array_equal(x, y)) and bool(np.array_equal(trend_slots(cutP)[2][k], trend_slots(A)[2][k]))
        one_, two_ = Panel({"SPY": data["SPY"][data["SPY"].index <= A.cal[i]]}, A.cal[:i + 1]), E["SPY"]
        same &= bool(np.allclose(vol_spy(one_)[1](0, i, np.zeros(1)), vol_spy(two_)[1](0, i, np.zeros(1)), equal_nan=True))
    checks.append(("Σήματα ίδια όταν κόβονται τα μελλοντικά δεδομένα (50 μέρες)", same, ""))
    workers = os.cpu_count() or 2
    with ProcessPoolExecutor(workers) as ex:
        nul = np.array(list(ex.map(null_job, [(k, A) for k in range(N_NULL)], chunksize=5)))
    mean, se = nul.mean(axis=0), nul.std(axis=0, ddof=1) / np.sqrt(N_NULL)
    ok = all(abs(mean[j]) < 2.5 * se[j] for j in (0, 2, 4)) and all(mean[j + 1] < mean[j] for j in (0, 2, 4))
    checks.append(("Τυχαίες τιμές χωρίς πλεονέκτημα: μηδενικό αποτέλεσμα πριν τα κόστη", ok,
                   ", ".join(f"{c} {mean[j]:+.1%}±{se[j]:.1%} → {mean[j + 1]:+.1%}" for c, j in (("C1", 0), ("C2", 2), ("C4", 4)))))

    # ── Αποτελέσματα και κανόνας
    ew = {t: x["eq"] for t, x in st.series(lambda P: trend_slots(P, always=True), st.lists).items()}
    mix = {}
    for t in TESTS:
        w = runs["C3"][0][t]["exp"]
        r = pd.concat([bot[t].pct_change(), spy[t].pct_change()], axis=1, join="inner").fillna(0.0)
        mix[t] = 10_000 * (1 + (1 - w) * r.iloc[:, 0] + w * r.iloc[:, 1]).cumprod()
    cst = {t: simulate(E["SPY"], *vol_spy(E["SPY"], const=runs["C4"][0][t]["exp"]), a, b)["eq"] for t, (_, a, b) in TESTS.items()}
    control = {"C1": ew, "C2": ew, "C3": mix, "C4": cst, "C5": spy}
    SL = spy_long(data)
    hc = simulate(SL, *vol_spy(SL), "1994-01-03", "2015-12-31")
    hk = simulate(SL, *vol_spy(SL, const=hc["exp"]), "1994-01-03", "2015-12-31")
    h_adv = float(excess(hc["eq"], hk["eq"])[0].mean() * 252)

    calls = {"A": calm_mom(A), "B": calm_mom(B)}
    swaps = {}
    for l, P in st.lists.items():   # πόσες αλλαγές κάνει το C1 κάθε μήνα
        s_, pol, inf = calls[l]
        w, sw = np.zeros(len(P.names)), []
        for k, i in enumerate(s_):
            t_ = pol(k, i, w)
            new = np.flatnonzero((t_ > 0) & (w == 0))
            sw.append(len(new))
            w = np.where(np.isnan(t_), w, t_)
        swaps[l] = sw
    rand = {}
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
        for c in ("C1", "C2", "C4"):
            rand[c] = np.array(list(ex.map(rand_job, [(c, k, qqq, swaps) for k in range(N_RANDOM)], chunksize=10)))

    res = {}
    for c in NAMES:
        base = eqs[c][0]
        r = {b: st.against(base, bench[b]) for b in bench}
        p = max(boot_p(r[b]["_d"].to_numpy()) for b in bench)
        nb = [{b: st.against(e, {t: bench[b][t] for t in TESTS})["pooled"] for b in bench} for e in eqs[c][1:]]
        ctl = st.against(base, control[c])
        ddx = {t: tuple(dd(x) for x in excess(base[t], bot[t])[1:]) for t in TESTS}
        rules = {1: all(v > 0 for v in r["bot"]["each"].values()), 2: all(v > 0 for v in r["qqq"]["each"].values()),
                 4: all(x >= y - 0.02 for x, y in ddx.values()), 5: all(v > 0 for n_ in nb for v in n_.values())}
        rules[6] = (ctl["each"]["T1"] > 0 and ctl["each"]["T2"] > 0 and h_adv > 0) if c == "C4" else \
            ctl["pooled"] > 0 and sum(v > 0 for v in ctl["each"].values()) >= 2
        lk, notes = True, []
        if c in rand:
            q95 = float(np.quantile(rand[c], 0.95))
            lk &= r["qqq"]["pooled"] > q95
            notes.append(f"τυχαίες εκδοχές: 95% κάτω από {q95 * 100:+.1f} μον./έτος, αυτό {r['qqq']['pooled'] * 100:+.1f}")
        if c in makers:
            late = {t: x["eq"] for t, x in st.series(makers[c][1][0], makers[c][0], delay=1).items()}
            for b in bench:
                y = st.against(late, bench[b])["pooled"]
                if r[b]["pooled"] > 0:
                    lk &= y > 0.5 * r[b]["pooled"]
                notes.append(f"με 1 μέρα καθυστέρηση έναντι {b}: {y * 100:+.1f}")
            peek = {t: x["eq"] for t, x in st.series(makers[c][1][0], makers[c][0], delay=-1).items()}
            notes.append(f"με σκόπιμη ματιά στο μέλλον έναντι bot: {st.against(peek, bot)['pooled'] * 100:+.1f}")
        if c in ("C1", "C2"):
            f = calm_mom if c == "C1" else trend_slots
            off = [st.series(lambda P, o=o: f(P, offset=o), st.lists) for o in range(21)]
            for b in bench:
                med = float(np.median([st.against({t: x["eq"] for t, x in o.items()}, bench[b])["pooled"] for o in off]))
                lk &= med > 0
                notes.append(f"διάμεσος 21 ημερών αλλαγής έναντι {b}: {med * 100:+.1f}")
        rules[7] = lk and all(k for _, k, _ in checks)
        stress = {}
        if c != "C3":
            pan, mk = makers[c] if c in makers else (E["MTUM"], [one])
            cases = {"spread 0,20%": {"side": 0.002}, "φόρος μερισμάτων": {"drag": 0.003 if c == "C5" else 0.004},
                     "μετρητά με τόκο 3%": {"cash_rate": 0.03}}
            if c in ("C4", "C5"):
                cases["χρέωση νύχτας 8%"] = {"drag": 0.08}
            for nm, kw in cases.items():
                stress[nm] = float(np.mean([desc(x["eq"])["cagr"] for x in st.series(mk[0], pan, **kw).values()]))
        else:
            stress["spread 0,20%"] = float(np.mean([desc(st.bot(l, a, b, 0.5, 0.002)[0])["cagr"] for l, a, b in TESTS.values()]))
        res[c] = {"p": p, "adv": {b: {k: v for k, v in r[b].items() if k != "_d"} for b in bench}, "rules": rules,
                  "neighbours": nb, "control": {k: v for k, v in ctl.items() if k != "_d"}, "dd_equal": ddx,
                  "notes": sorted(notes), "stress": stress,
                  "stats": {t: desc(base[t]) | {k: runs[c][0][t][k] for k in ("exp", "turn", "trades")} for t in TESTS}}
    ordered, still = sorted(res, key=lambda c: res[c]["p"]), True
    for k, c in enumerate(ordered):
        still &= res[c]["p"] <= 0.05 / (5 - k)
        res[c]["rules"][3] = bool(still)
    for c in res:
        rl = res[c]["rules"]
        res[c]["verdict"] = ("ΠΕΡΝΑ" if all(rl.values()) else "ΥΠΟΣΧΕΤΑΙ, ΧΩΡΙΣ ΑΠΟΔΕΙΞΗ" if all(v for k, v in rl.items() if k != 3)
                             else "ΑΠΟΡΡΙΠΤΕΤΑΙ")
    # Αφαίρεση των 5 καλύτερων μετοχών (εκ των υστέρων, μόνο για ενημέρωση)
    best = {l: sorted(P.names, key=lambda s, P=P: -P.C[-1, P.names.index(s)] / P.C[P.i("2016-01-01"), P.names.index(s)])[:5]
            for l, P in st.lists.items()}
    keep = Study({s: d for s, d in data.items() if s not in best["A"] + best["B"]})
    keep.warm([(None, None)])
    kb = {t: keep.bot(*TESTS[t])[0] for t in TESTS}
    hind = {"bot": float(np.mean([desc(x)["cagr"] for x in kb.values()]))}
    for c, f in (("C1", calm_mom), ("C2", trend_slots), ("ίσα βάρη", lambda P: trend_slots(P, always=True))):
        e = {t: x["eq"] for t, x in keep.series(f, keep.lists).items()}
        hind[c] = float(np.mean([desc(x)["cagr"] for x in e.values()]))

    refs = {"Το σημερινό bot": bot, "Αγορά και κράτηση QQQ": qqq, "Αγορά και κράτηση SPY": spy, "Όλες οι μετοχές με ίσα βάρη": ew}
    rs = {n: {t: desc(e[t]) for t in TESTS} for n, e in refs.items()}
    out = ["# Υπάρχει καλύτερο σύστημα από το σημερινό bot;", "",
           f"Δεδομένα έως {END:%d/%m/%Y} (αποτύπωμα {h}). {len(st.A)} μετοχές του bot (A) και {len(st.B)} άλλες (B). Οι κανόνες "
           "και το κριτήριο γράφτηκαν πριν από τα αποτελέσματα. Κόστη: spread 0,07% ανά πράξη και 0,7% στο κέρδος/ζημιά "
           "για μετατροπή νομίσματος, και για τα σημεία αναφοράς. Δεν αλλάζει τίποτα στο bot.", "",
           "## Αποδόσεις", "", "T1 = μετοχές του bot 2016–21, T2 = μετοχές του bot 2022–σήμερα, T3 = άλλες μετοχές 2016–σήμερα.", "",
           "| | T1 ανά έτος / πτώση / Sharpe | T2 | T3 |", "|---|---|---|---|"]
    cell = lambda s: f"{pct(s['cagr'])} / {pct(s['dd'])} / {num(s['sharpe'])}"
    out += [f"| {n} | " + " | ".join(cell(s[t]) for t in TESTS) + " |" for n, s in rs.items()]
    out += [f"| **{c}** {NAMES[c]} | " + " | ".join(cell(res[c]["stats"][t]) for t in TESTS) + " |" for c in NAMES]
    out += ["", "## Πλεονέκτημα με ίδιο ρίσκο (μονάδες τον χρόνο) και κανόνας", "",
            "| | έναντι bot T1 / T2 / T3 | έναντι QQQ T1 / T2 / T3 | p | Κανόνες που απέτυχε | Αποτέλεσμα |", "|---|---|---|---|---|---|"]
    three = lambda d: " / ".join(f"{d[t] * 100:+.1f}".replace(".", ",") for t in TESTS)
    for c in NAMES:
        r = res[c]
        bad = [str(k) for k in sorted(r["rules"]) if not r["rules"][k]]
        out.append(f"| **{c}** | {three(r['adv']['bot']['each'])} | {three(r['adv']['qqq']['each'])} | {num(r['p'], 3)} | "
                   f"{', '.join(bad) or '–'} | {r['verdict']} |")
    out += ["", "## Έλεγχοι", ""] + [f"- {'✓' if k else '✗'} {n}" + (f" ({x})" if x else "") for n, k, x in checks]
    out += [f"- {c}: " + " · ".join(res[c]["notes"]) for c in NAMES if res[c]["notes"]]
    out += [f"- C4 στα χρόνια 1994–2015 έναντι σταθερού SPY: {h_adv * 100:+.1f} μονάδες τον χρόνο.",
            f"- Χωρίς τις 5 καλύτερες μετοχές κάθε λίστας (A: {', '.join(best['A'])}, B: {', '.join(best['B'])}), μέση ετήσια: "
            + ", ".join(f"{k} {pct(v)}" for k, v in hind.items()) + ".", "", "## Τι δεν δείχνει", "",
            "- Και οι δύο λίστες έχουν σημερινές μεγάλες εταιρείες: φουσκώνει το bot, το C1, το C2, το C3 και τα ίσα βάρη.",
            "- Τα χρόνια από το 2016 ήταν πολύ καλά για τις αμερικανικές μετοχές, και έχουν ξαναχρησιμοποιηθεί σε έρευνες.",
            "- «Απορρίπτεται» σημαίνει «δεν αποδείχθηκε καλύτερο», όχι «άχρηστο»: μικρές βελτιώσεις δεν φαίνονται σε 11 χρόνια.",
            "- Δεν έγιναν: η δοκιμή αγορών μία μέρα μετά τις πωλήσεις και ο έλεγχος ελάχιστων μεγεθών του C2."]
    (ROOT / "reports" / "research_systems.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    (ROOT / "reports" / "research_systems.json").write_text(json.dumps(
        {"hash": h, "refs": rs, "candidates": res, "checks": checks, "hindsight": hind, "best": best, "c4_history": h_adv},
        ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
