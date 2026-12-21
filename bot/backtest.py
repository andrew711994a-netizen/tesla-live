"""Backtest χαρτοφυλακίου με όρια ρίσκου, κόστη και έλεγχο σε «άγνωστα» χρόνια.

Εκτέλεση:  python -m bot.backtest
Γράφει τα αποτελέσματα στο reports/backtest.md
"""

from __future__ import annotations

import bisect
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .strategy import Params, market_ok, signals

ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((Path(__file__).parent / "config.json").read_text(encoding="utf-8"))

PERIODS = {
    "Όλη η περίοδος": ("2016-01-01", None),
    "2016–2021 (εκπαίδευση)": ("2016-01-01", "2021-12-31"),
    "2022–σήμερα (χρησιμοποιήθηκε κι αυτό στην επιλογή κανόνων)": ("2022-01-01", None),
}


@dataclass
class Risk:
    risk_per_trade: float = 0.01
    max_positions: int = 5
    max_total_risk: float = 0.05
    max_notional: float = 1.0
    use_market_filter: bool = True


@dataclass
class Costs:
    per_side: float = 0.001
    financing_annual: float = 0.08
    fx_on_pnl: float = 0.0      # χρέωση μετατροπής νομίσματος πάνω στο κέρδος ή τη ζημιά κάθε κλεισίματος


def fills() -> dict:
    """Πώς εκτελεί η Capital.com στόχο και stop σε σχέση με τις τιμές του Yahoo (config "fills", μετρημένο στο
    reports/research_fills.md). Το χρησιμοποιούν το backtest και το εικονικό ημερολόγιο του bot."""
    f = CONFIG.get("fills", {})
    return {"tp_shift": float(f.get("tp_shift", 0.0)), "stop_shift": float(f.get("stop_shift", 0.0))}


def run(data: dict[str, pd.DataFrame], p: Params, risk: Risk, costs: Costs,
        start: str, end: str | None = None, market: pd.DataFrame | None = None,
        initial: float = 10_000.0, events: dict[str, list[pd.Timestamp]] | None = None,
        block: int = 0, exit_before: bool = False, tp_shift: float = 0.0, stop_shift: float = 0.0,
        broker_adj: float = 0.0, day_fill=None, sig_mod=None, allow: pd.Series | None = None,
        risk_scale: pd.Series | None = None, sessions: pd.DatetimeIndex | None = None,
        brake: float = 0.0, sleeve: tuple[pd.DataFrame, float] | None = None) -> dict:
    """events: οι συνεδριάσεις με αποτελέσματα ανά μετοχή. block: καμία αγορά αν έρχονται αποτελέσματα στις
    επόμενες block συνεδριάσεις. exit_before: κλείσιμο στο άνοιγμα της συνεδρίασης πριν από τα αποτελέσματα.
    tp_shift/stop_shift: η Capital.com κλείνει στόχο και stop όταν η τιμή πώλησης (bid) φτάσει το επίπεδο, και
    το bid είναι λίγο κάτω από τις τιμές του Yahoo. Με αυτά ο στόχος πιάνεται όταν το υψηλό του Yahoo φτάσει
    tp·(1+tp_shift) και το stop όταν το χαμηλό πέσει στο stop·(1+stop_shift), και η πώληση γίνεται ακριβώς στο
    επίπεδο (το spread είναι ήδη μέσα στο bid). 0 και τα δύο = άγγιγμα στο Yahoo και κόστος spread (παλιό backtest).
    broker_adj: μόνο για έρευνα· stop και στόχος καταχωρούνται στην Capital.com τόσο % πιο χαμηλά.
    day_fill: μόνο για έρευνα· (μετοχή, μέρα) → (tp_shift, stop_shift) εκείνης της μέρας, αντί για σταθερά.
    sig_mod / allow / risk_scale: μόνο για έρευνα· αλλαγή των σημάτων ανά μετοχή, επιπλέον φίλτρο νέων αγορών
    (μέρα του σήματος → True/False) και πολλαπλασιαστής του ρίσκου ανά συναλλαγή (μέρα αγοράς → αριθμός).
    Μια στήλη risk_mult στα σήματα (μέσω sig_mod) πολλαπλασιάζει το ρίσκο ενός μόνο σήματος· μια στήλη trail
    ανεβάζει το stop μιας ανοιχτής θέσης σε εκείνο το επίπεδο (ποτέ δεν το κατεβάζει).
    sessions: οι επόμενες συνεδριάσεις, για αποτελέσματα μετά το τελευταίο κερί (εικονικό ημερολόγιο).
    brake: το φρένο του bot· καμία νέα αγορά όσο η αξία είναι τόσο κάτω από το υψηλότερο σημείο (0 = χωρίς).
    sleeve: μόνο για έρευνα· (κεριά ETF, ανώτατο ποσοστό) → τα αδιάθετα μπαίνουν σε ETF και πουλιούνται πρώτα όταν
    χρειάζονται για μετοχές."""
    sigs = {s: signals(df, p) for s, df in data.items()}
    if sig_mod is not None:
        sigs = {s: sig_mod(s, sg) for s, sg in sigs.items()}
    mkt = market_ok(market, p) if (risk.use_market_filter and market is not None) else None
    end_ts = pd.Timestamp(end) if end else None
    dates = sorted(set().union(*[df.index for df in data.values()]))
    dates = [d for d in dates if d >= pd.Timestamp(start) and (end_ts is None or d <= end_ts)]
    pos_of = {d: i for i, d in enumerate(dates)}
    if sessions is not None and dates and end_ts is None:
        pos_of |= {s: len(dates) + k for k, s in enumerate(sessions[sessions > dates[-1]])}
    ev_idx = {sym: sorted(pos_of[e] for e in evs if e in pos_of) for sym, evs in (events or {}).items()}

    def to_event(sym: str, i: int) -> int | None:
        """Πόσες συνεδριάσεις μέχρι τα επόμενα αποτελέσματα (μετά τη συνεδρίαση i)."""
        lst = ev_idx.get(sym)
        if not lst:
            return None
        k = bisect.bisect_right(lst, i)
        return lst[k] - i if k < len(lst) else None

    cash, equity = initial, initial
    positions: dict[str, dict] = {}
    pending: list[tuple] = []
    trades: list[dict] = []
    curve: list[tuple] = []
    last_close: dict[str, float] = {}
    prev_d = None
    days_invested = 0
    peak, halted = initial, None
    etf = {"q": 0.0, "avg": 0.0, "target": 0.0, "w": []}

    def etf_trade(dq: float, px: float) -> None:
        nonlocal cash
        if dq < 0:
            cash += -dq * px * (1 - costs.per_side) - abs(-dq * (px - etf["avg"])) * costs.fx_on_pnl
        else:
            cash -= dq * px * (1 + costs.per_side)
            etf["avg"] = (etf["q"] * etf["avg"] + dq * px) / (etf["q"] + dq)
        etf["q"] += dq

    bid_fill = bool(tp_shift or stop_shift or day_fill)

    def close_pos(s: str, px: float, d, reason: str, at_level: bool = False):
        """at_level: πώληση στο επίπεδο stop/στόχου της Capital.com, που είναι ήδη τιμή bid (χωρίς άλλο spread)."""
        nonlocal cash
        pos = positions.pop(s)
        exit_cost = 0.0 if at_level else pos["qty"] * px * costs.per_side
        exit_cost += abs(pos["qty"] * (px - pos["entry"])) * costs.fx_on_pnl
        cash += pos["qty"] * px - exit_cost
        pnl = pos["qty"] * (px - pos["entry"]) - pos["entry_cost"] - exit_cost - pos["fin"]
        trades.append({"symbol": s, "entry_date": pos["entry_date"], "exit_date": d,
                       "entry": pos["entry"], "exit": px, "qty": pos["qty"], "pnl": pnl,
                       "r": pnl / (pos["qty"] * pos["dist"]), "reason": reason})

    def levels(s: str, d) -> tuple[float, float]:
        """Πού πρέπει να φτάσει το Yahoo για να εκτελεστούν stop και στόχος."""
        pos = positions[s]
        if day_fill is None:
            return pos["stop"], pos["tp"]
        ts_d, ss_d = day_fill(s, d)
        return pos["stop_lvl"] * (1 + ss_d), pos["tp_lvl"] * (1 + ts_d)

    def check_open(s: str, row, d) -> None:
        """Παλιά θέση που ανοίγει ήδη πέρα από το stop ή τον στόχο: πώληση στο άνοιγμα."""
        stop_t, tp_t = levels(s, d)
        if row["Open"] <= stop_t:
            close_pos(s, row["Open"], d, "Stop")
        elif row["Open"] >= tp_t:
            close_pos(s, row["Open"], d, "Στόχος")

    def check_intraday(s: str, row, d) -> None:
        """Μέσα στη μέρα· αν πιάστηκαν και τα δύο επίπεδα, μετράει το stop."""
        pos = positions[s]
        stop_t, tp_t = levels(s, d)
        if row["Low"] <= stop_t:
            close_pos(s, pos["stop_lvl"], d, "Stop", bid_fill)
        elif row["High"] >= tp_t:
            close_pos(s, pos["tp_lvl"], d, "Στόχος", bid_fill)

    for d in dates:
        # 1) Έξοδοι στο άνοιγμα
        for s in list(positions):
            df = data[s]
            if d not in df.index:
                continue
            row = df.loc[d]
            if positions[s]["exit_pending"]:
                close_pos(s, row["Open"], d, positions[s]["exit_pending"])
            else:
                check_open(s, row, d)

        # 2) Νέες θέσεις στο άνοιγμα (από σήματα της χθεσινής μέρας)
        for s, stop, tp, dist, smult in pending:
            if s in positions or len(positions) >= risk.max_positions or d not in data[s].index:
                continue
            row = data[s].loc[d]
            o = row["Open"]
            if not (stop < o < tp) or dist <= 0:
                continue
            dist = o - stop   # όπως το bot: το ρίσκο μετριέται από την τιμή αγοράς ως το stop
            if block and (n := to_event(s, pos_of[d])) is not None and n <= block:
                continue
            eq = equity
            mult = (1.0 if risk_scale is None else float(risk_scale.get(d, 1.0))) * smult
            qty = eq * risk.risk_per_trade * mult / dist
            notional_used = sum(ps["qty"] * last_close.get(x, ps["entry"]) for x, ps in positions.items())
            qty = min(qty, max(0.0, risk.max_notional * eq - notional_used) / o)
            risk_used = sum(ps["qty"] * ps["dist"] for ps in positions.values())
            qty = min(qty, max(0.0, risk.max_total_risk * eq - risk_used) / dist)
            if qty * o < 0.02 * eq:
                continue
            entry_cost = qty * o * costs.per_side
            if sleeve and etf["q"] > 0 and cash < qty * o + entry_cost:
                eo = sleeve[0].at[d, "Open"]
                etf_trade(-min(etf["q"], (qty * o + entry_cost - cash) / (eo * (1 - costs.per_side)) * 1.001), eo)
            cash -= qty * o + entry_cost
            stop_b, tp_b = stop * (1 - broker_adj), tp * (1 - broker_adj)   # επίπεδα στην Capital.com
            positions[s] = {"qty": qty, "entry": o, "stop": stop_b * (1 + stop_shift), "tp": tp_b * (1 + tp_shift),
                            "stop_lvl": stop_b, "tp_lvl": tp_b, "dist": dist,
                            "entry_date": d, "entry_cost": entry_cost, "fin": 0.0,
                            "bars": 0, "exit_pending": ""}
        pending = []
        if sleeve and d in sleeve[0].index:
            eo = sleeve[0].at[d, "Open"]
            gap = etf["target"] - etf["q"] * eo
            if abs(gap) > 0.10 * equity:
                dq = max(-etf["q"], gap / eo) if gap < 0 else min(gap, max(0.0, cash) / (1 + costs.per_side)) / eo
                if dq:
                    etf_trade(dq, eo)

        # 2β) Stop και στόχοι μέσα στη μέρα, ΜΕΤΑ τις αγορές: τα χρήματα και οι θέσεις που ελευθερώνονται
        # το απόγευμα δεν υπάρχουν ακόμα στο πρωινό άνοιγμα (το παλιό backtest τα ξόδευε από το πρωί)
        for s in list(positions):
            if d in data[s].index:
                check_intraday(s, data[s].loc[d], d)

        # 3) Κλείσιμο ημέρας: αποτίμηση, κόστος χρηματοδότησης, έξοδοι για αύριο
        nights = (d - prev_d).days if prev_d is not None else 1
        for s, pos in positions.items():
            if d in data[s].index:
                last_close[s] = data[s].at[d, "Close"]
            px = last_close.get(s, pos["entry"])
            fin = pos["qty"] * px * costs.financing_annual * nights / 365
            cash -= fin
            pos["fin"] += fin
            if d not in sigs[s].index:
                continue
            if "trail" in sigs[s].columns:   # μόνο για έρευνα: stop που ανεβαίνει (trailing), από το επόμενο πρωί
                tv = float(sigs[s].at[d, "trail"]) * (1 - broker_adj)
                if tv == tv and tv > pos["stop_lvl"]:
                    pos["stop_lvl"], pos["stop"] = tv, tv * (1 + stop_shift)
            if pos["entry_date"] != d:
                pos["bars"] += 1
            if pos["bars"] >= p.max_bars:
                pos["exit_pending"] = "Χρόνος"
            elif p.trend_exit and bool(sigs[s].at[d, "trend_broken"]):
                pos["exit_pending"] = "Τάση"
            elif exit_before and (n := to_event(s, pos_of[d])) is not None and n <= 2:
                pos["exit_pending"] = "Αποτελέσματα"
        for s in data:
            if d in data[s].index:
                last_close[s] = data[s].at[d, "Close"]
        equity = cash + sum(ps["qty"] * last_close.get(s, ps["entry"]) for s, ps in positions.items())
        if sleeve:
            etf["px"] = sleeve[0]["Close"].asof(d)
            equity += etf["q"] * etf["px"]
            etf["w"].append(etf["q"] * etf["px"] / equity)
        curve.append((d, equity, cash))
        peak = max(peak, equity)
        if positions:
            days_invested += 1

        # 4) Νέα σήματα στο κλείσιμο
        allowed = True if mkt is None else bool(mkt.get(d, False))
        if allow is not None:
            allowed = allowed and bool(allow.get(d, True))
        if brake and equity < peak * (1 - brake):
            halted = halted or d
            allowed = False
        if allowed:
            cands = []
            for s, sg in sigs.items():
                if s in positions or d not in sg.index or not bool(sg.at[d, "long_sig"]):
                    continue
                cands.append((sg.at[d, "mom63"] if not math.isnan(sg.at[d, "mom63"]) else -9, s,
                              sg.at[d, "stop"], sg.at[d, "tp"], p.sl_atr * sg.at[d, "atr"],
                              float(sg.at[d, "risk_mult"]) if "risk_mult" in sg.columns else 1.0))
            cands.sort(reverse=True)
            pending = [(s, stop, tp, dist, m) for _, s, stop, tp, dist, m in cands]
        if sleeve:   # πόσα μένουν ελεύθερα αύριο: μετά τις μετοχές που κρατάμε και τις αγορές που σχεδιάζονται
            keep = {s: ps for s, ps in positions.items() if not ps["exit_pending"]}
            used = sum(ps["qty"] * last_close.get(s, ps["entry"]) for s, ps in keep.items())
            rused, n_keep = sum(ps["qty"] * ps["dist"] for ps in keep.values()), len(keep)
            for s, stop, _, _, m in pending:
                c = last_close[s]
                if n_keep >= risk.max_positions or c <= stop:
                    continue
                q = min(equity * risk.risk_per_trade * m / (c - stop), max(0.0, risk.max_notional * equity - used) / c,
                        max(0.0, risk.max_total_risk * equity - rused) / (c - stop))
                if q * c >= 0.02 * equity:
                    used, rused, n_keep = used + q * c, rused + q * (c - stop), n_keep + 1
            etf["target"] = min(max(equity - used - 0.02 * equity, 0.0), sleeve[1] * equity)
        prev_d = d

    # Κλείσιμο ό,τι μένει ανοιχτό στην τελευταία τιμή
    if dates:
        for s in list(positions):
            close_pos(s, last_close.get(s, positions[s]["entry"]), dates[-1], "Τέλος")
        if sleeve and etf["q"]:
            etf_trade(-etf["q"], etf["px"])
        if sleeve:
            curve[-1] = (dates[-1], cash, cash)
    idx = [d for d, _, _ in curve]
    eq_series = pd.Series([e for _, e, _ in curve], index=idx, dtype=float)
    cash_series = pd.Series([c for _, _, c in curve], index=idx, dtype=float)   # αδιάθετα στο κλείσιμο
    return {"trades": trades, "equity": eq_series, "cash": cash_series, "initial": initial, "halted": halted, "sleeve_w": float(np.mean(etf["w"])) if etf["w"] else 0.0,
            "exposure": days_invested / max(len(dates), 1)}


def stats(res: dict) -> dict:
    eq, tr = res["equity"], res["trades"]
    if eq.empty:
        return {}
    total = eq.iloc[-1] / res["initial"] - 1
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    cagr = (eq.iloc[-1] / res["initial"]) ** (1 / years) - 1
    dd = (eq / eq.cummax() - 1).min()
    pnl = np.array([t["pnl"] for t in tr]) if tr else np.array([])
    wins, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    daily = eq.resample("D").last().dropna().pct_change().dropna()
    sharpe = daily.mean() / daily.std() * math.sqrt(252) if daily.std() > 0 else 0.0
    return {
        "total": total, "cagr": cagr, "max_dd": dd, "trades": len(tr),
        "win": float((pnl > 0).mean()) if len(pnl) else 0.0,
        "pf": float(wins / losses) if losses > 0 else float("inf"),
        "avg_r": float(np.mean([t["r"] for t in tr])) if tr else 0.0,
        "sharpe": sharpe, "exposure": res["exposure"],
    }


def every_signal(risk: Risk) -> Risk:
    """Κάθε σήμα σαν να αγοράστηκε: χωρίς όριο θέσεων, ρίσκου ή κεφαλαίου.

    Μόνο για στατιστικά ανά συναλλαγή: το R και το % μιας συναλλαγής δεν εξαρτώνται από το μέγεθος της θέσης.
    """
    return Risk(risk.risk_per_trade, 10**6, 1e9, 1e9, risk.use_market_filter)


def trade_stats(trades: list[dict], window: int = 30) -> dict:
    """Στατιστικά ανά συναλλαγή μετά τα κόστη, για σύγκριση με το εικονικό ημερολόγιο του bot."""
    if not trades:
        return {"trades": 0}
    tr = sorted(trades, key=lambda t: t["exit_date"])
    r = pd.Series([t["r"] for t in tr], dtype=float)
    pc = np.array([t["pnl"] / (t["qty"] * t["entry"]) for t in tr])
    out = {"trades": len(tr), "win": float((r > 0).mean()), "avg_r": float(r.mean()),
           "avg_pct": float(pc.mean()), "total_r": float(r.sum())}
    if len(r) >= window:   # πόσο κυμαίνονται 30 συνεχόμενες συναλλαγές, ακόμα κι όταν η στρατηγική δουλεύει
        roll = r.rolling(window).mean().dropna()
        out |= {"avg_r_p05": float(roll.quantile(0.05)), "avg_r_p95": float(roll.quantile(0.95)),
                "neg_share": float((roll < 0).mean())}
    return out


def buy_hold(df: pd.DataFrame, start: str, end: str | None) -> dict:
    c = df["Close"]
    c = c[c.index >= pd.Timestamp(start)]
    if end:
        c = c[c.index <= pd.Timestamp(end)]
    eq = c / c.iloc[0] * 10_000
    return stats({"equity": eq, "trades": [], "initial": 10_000.0, "exposure": 1.0})


def pct(x: float) -> str:
    return f"{x * 100:+.1f}%".replace(".", ",")


def num(x: float, d: int = 2) -> str:
    return "∞" if x == float("inf") else f"{x:.{d}f}".replace(".", ",")


def row(name: str, st: dict) -> str:
    if not st:
        return f"| {name} | – | – | – | – | – | – | – |"
    return (f"| {name} | {pct(st['total'])} | {pct(st['cagr'])} | {pct(st['max_dd'])} | "
            f"{st['trades']} | {st['win'] * 100:.0f}% | {num(st['pf'])} | {num(st['sharpe'])} |")


HEAD = ("| | Συνολικό | Ανά έτος | Μέγ. πτώση | Συναλλαγές | Επιτυχία | Profit factor | Sharpe |\n"
        "|---|---|---|---|---|---|---|---|")


FX_FEE = 0.007   # έως 0,7% στο κέρδος ή τη ζημιά: χρέωση μετατροπής της Capital.com για λογαριασμό σε ευρώ (προς επιβεβαίωση)


def realistic(sets: dict[str, dict], market: pd.DataFrame, p: Params, risk: Risk, costs: Costs) -> tuple[list[str], dict]:
    """Το ίδιο bot με πιο ρεαλιστικές παραδοχές, μία μία πάνω στην προηγούμενη."""
    from dataclasses import replace

    from .data import earnings_times
    from .research_fills import day_sampler
    from .strategy import event_sessions

    f = ROOT / "reports" / "research_fills.json"
    measure = json.loads(f.read_text(encoding="utf-8")).get("measure") if f.exists() else None
    block = int(CONFIG.get("earnings", {}).get("block_sessions", 0))
    fee, brake = replace(costs, fx_on_pnl=FX_FEE), CONFIG["risk"]["max_drawdown_stop"]
    out = ["## 1β. Τι να περιμένεις στην πράξη (2016–σήμερα)", "",
           "Κάθε γραμμή προσθέτει μία παραδοχή στην προηγούμενη. Οι 60 άλλες μετοχές είναι ο πιο τίμιος έλεγχος, γιατί "
           "οι 49 του bot διαλέχτηκαν ανάμεσα σε σημερινές μεγάλες εταιρείες. Και οι δύο λίστες όμως έχουν μόνο "
           "εταιρείες που επιβίωσαν, άρα ακόμα και αυτά είναι μάλλον αισιόδοξα. Τα μερίσματα μετρούν χωρίς φόρο.", ""]
    res = {}
    for name, data in sets.items():
        if not data:
            out += [f"### {name}", "", "Δεν ήρθαν δεδομένα.", ""]
            continue
        ev = {}
        for s, df in data.items():
            try:
                ev[s] = event_sessions(earnings_times(s, tries=2), df.index)
            except Exception:
                pass
        steps = [("Όπως ο πίνακας 1", costs, [fills()], {})]
        ek = {"events": ev, "block": block}
        steps.append((f"+ καμία αγορά πριν τα αποτελέσματα ({len(ev)}/{len(data)} μετοχές)", costs, [fills()], ek))
        days = [{"day_fill": day_sampler(measure, k)} for k in (1, 2, 3)] if measure else [fills()]
        if measure:
            steps.append(("+ εκτέλεση που αλλάζει κάθε μέρα όπως στη μέτρηση (μέσος 3 σειρών)", costs, days, ek))
        steps.append(("+ χρέωση μετατροπής 0,7% στο κέρδος/ζημιά", fee, days, ek))
        steps.append((f"+ φρένο −{brake:.0%} (χωρίς παρέμβαση του χρήστη)", fee, days, ek | {"brake": brake}))
        out += [f"### {name}", "", "| | Ανά έτος | Μέγ. πτώση | Sharpe | Συναλλαγές | Πρώτη ενεργοποίηση φρένου |",
                "|---|---|---|---|---|---|"]
        for label, cst, variants, kw in steps:
            rs = [run(data, p, risk, cst, "2016-01-01", None, market, **v, **kw) for v in variants]
            st = [stats(r) for r in rs]
            mean = {k: float(np.mean([x[k] for x in st])) for k in ("cagr", "max_dd", "sharpe", "trades")}
            halts = [f"{r['halted']:%m/%Y}" for r in rs if r["halted"] is not None]
            res[f"{name} | {label}"] = mean | {"halted": halts}
            out.append(f"| {label} | {pct(mean['cagr'])} | {pct(mean['max_dd'])} | {num(mean['sharpe'])} | "
                       f"{mean['trades']:.0f} | {', '.join(halts) or ('όχι' if 'brake' in kw else '–')} |")
        out.append("")
    return out, res


def main() -> None:
    from .data import daily, load_all
    from .research_params import OTHER

    p = Params.from_dict(CONFIG["strategy"])
    symbols = list(CONFIG["universe"])
    market_sym = CONFIG["market_symbol"]
    data = load_all(sorted(set(symbols + [market_sym])))
    market = data[market_sym]
    tradable = {s: data[s] for s in symbols}

    rk = CONFIG["risk"]
    real_costs = Costs(**CONFIG["costs"])
    lev_costs = Costs(**CONFIG["costs_leveraged_cfd"])
    fl = fills()

    def rcfg(filt: bool) -> Risk:
        return Risk(rk["risk_per_trade"], rk["max_positions"], rk["max_total_risk"], rk["max_notional"], filt)

    runs = [
        ("Capital.com 1:1, με φίλτρο αγοράς", rcfg(True), real_costs),
        ("Capital.com 1:1, χωρίς φίλτρο", rcfg(False), real_costs),
        ("Σύγκριση: CFD με μόχλευση (χρέωση νύχτας 8%)", rcfg(True), lev_costs),
    ]

    out = ["# Αποτελέσματα backtest", "",
           f"Δεδομένα έως {max(df.index[-1] for df in data.values()):%d/%m/%Y}. "
           f"Διορθώθηκε στις 21/12/2026: τα χρήματα από stop και στόχους της ίδιας μέρας δεν ξοδεύονται πια από το πρωί. "
           f"Αρχικό κεφάλαιο 10.000 $ σε κάθε έλεγχο. Μετοχές: {', '.join(symbols)}.", "",
           "## 1. Χαρτοφυλάκιο (όλες οι μετοχές μαζί)", "",
           f"Ρίσκο {rk['risk_per_trade']:.2%} ανά συναλλαγή, έως {rk['max_positions']} θέσεις, "
           f"συνολικό ρίσκο έως {rk['max_total_risk']:.0%}, σύνολο θέσεων έως το κεφάλαιο. "
           f"Κόστος (spread) {real_costs.per_side:.2%} ανά πράξη. " +
           (f"Στόχος και stop όπως τα εκτελεί η Capital.com (στην τιμή πώλησης): ο στόχος πιάνεται όταν το υψηλό "
            f"του Yahoo τον ξεπεράσει κατά {fl['tp_shift']:.2%} και το stop όταν το χαμηλό φτάσει "
            f"{fl['stop_shift']:.2%} πάνω από αυτό (μέτρηση: `reports/research_fills.md`)."
            if any(fl.values()) else "Στόχος και stop: με το άγγιγμα των τιμών του Yahoo."), ""]
    summary = {}
    for period, (start, end) in PERIODS.items():
        out += [f"### {period}", "", HEAD]
        for name, r, cst in runs:
            st = stats(run(tradable, p, r, cst, start, end, market, **fl))
            summary[f"{period} | {name}"] = st
            out.append(row(name, st))
        bh = buy_hold(market, start, end)
        summary[f"{period} | Αγορά και κράτηση Nasdaq-100"] = bh
        out += [row("Σύγκριση: αγορά και κράτηση Nasdaq-100", bh), ""]

    unseen = {}
    for s in OTHER:
        try:
            df = daily(s)
            if s not in tradable and df.index[0] <= pd.Timestamp("2015-01-01"):
                unseen[s] = df
        except Exception as e:
            print(f"{s}: {e}")
    lines, summary_real = realistic({"Οι 49 μετοχές του bot": tradable,
                                     f"{len(unseen)} μετοχές που το bot δεν χρησιμοποιεί": unseen},
                                    market, p, rcfg(True), real_costs)
    out += lines

    # Έλεγχος ότι η Python βγάζει τα ίδια με το TradingView (κάθε μετοχή μόνη, κόστη όπως στο Pine)
    tv_risk = Risk(rk["risk_per_trade"], 1, 1.0, 1.0, False)
    tv_costs = Costs(per_side=0.0005, financing_annual=0.0)
    out += ["## 2. Κάθε μετοχή μόνη της (ρυθμίσεις όπως στο TradingView, για σύγκριση)", "", HEAD]
    per_symbol = {}
    for s in symbols:
        st = stats(run({s: data[s]}, p, tv_risk, tv_costs, "2016-01-01", None))
        per_symbol[s] = st
        out.append(row(s, st))
    out.append("")

    # Μέτρο σύγκρισης για το εικονικό ημερολόγιο του bot (journal/virtual_trades.csv)
    every = every_signal(rcfg(True))
    out += ["## 3. Κάθε σήμα χωριστά (μέτρο σύγκρισης για το εικονικό ημερολόγιο)", "",
            "Κάθε σήμα σαν να αγοράστηκε, χωρίς όριο θέσεων ή κεφαλαίου, με φίλτρο αγοράς και κόστη Capital.com 1:1, "
            "όπως το `journal/virtual_trades.csv`. R: αποτέλεσμα σε πολλαπλάσια του αρχικού ρίσκου "
            "(−1 ≈ έπιασε το stop, +1,5 ≈ έπιασε τον στόχο). Το εύρος δείχνει πόσο κυμαίνεται το μέσο R "
            "30 συνεχόμενων συναλλαγών μόνο από τύχη.", "",
            "| | Συναλλαγές | Επιτυχία | Μέσο R | Μέσο αποτέλεσμα | Μέσο R σε 30 συνεχόμενες (5%–95%) | 30άδες με ζημιά |",
            "|---|---|---|---|---|---|---|"]
    every_stats = {}
    for period, (start, end) in PERIODS.items():
        ts = trade_stats(run(tradable, p, every, real_costs, start, end, market, **fl)["trades"])
        every_stats[period] = ts
        if ts["trades"] == 0:
            out.append(f"| {period} | 0 | – | – | – | – | – |")
            continue
        band = (f"{num(ts['avg_r_p05'])} έως {num(ts['avg_r_p95'])}" if "avg_r_p05" in ts else "–")
        neg = f"{ts['neg_share'] * 100:.0f}%" if "neg_share" in ts else "–"
        out.append(f"| {period} | {ts['trades']} | {ts['win'] * 100:.0f}% | {num(ts['avg_r'])} | "
                   f"{pct(ts['avg_pct'])} | {band} | {neg} |")
    out.append("")

    path = ROOT / "reports"
    path.mkdir(exist_ok=True)
    (path / "backtest.md").write_text("\n".join(out), encoding="utf-8")
    (path / "backtest.json").write_text(json.dumps({"portfolio": summary, "realistic": summary_real, "per_symbol": per_symbol,
                                                    "every_signal": every_stats},
                                                   ensure_ascii=False, indent=1, default=float),
                                        encoding="utf-8")
    print("\n".join(out))


def main_intraday(interval: str = "1h") -> None:
    """Η ίδια στρατηγική σε ωριαία κεριά, συγκριτικά με την ημερήσια στο ίδιο διάστημα (~2 χρόνια)."""
    from .data import intraday, load_all

    p = Params.from_dict(CONFIG["strategy"])
    symbols = list(CONFIG["universe"])
    market_sym = CONFIG["market_symbol"]
    data = {s: intraday(s, interval) for s in sorted(set(symbols + [market_sym]))}
    daily_data = load_all(sorted(set(symbols + [market_sym])), start="2023-01-01")
    rk = CONFIG["risk"]
    risk = Risk(rk["risk_per_trade"], rk["max_positions"], rk["max_total_risk"], rk["max_notional"], True)
    costs = Costs(**CONFIG["costs"])

    first = max(df.index[0] for df in data.values())
    start = (first + pd.Timedelta(days=60)).normalize()      # προθέρμανση για τον EMA 200 κεριών
    split = start + (max(df.index[-1] for df in data.values()) - start) / 2
    periods = {
        f"Όλο το διάστημα ({start:%m/%Y}–σήμερα)": (start, None),
        f"Πρώτο μισό ({start:%m/%Y}–{split:%m/%Y})": (start, split),
        f"Δεύτερο μισό ({split:%m/%Y}–σήμερα)": (split, None),
    }
    out = [f"# Στρατηγική σε κεριά {interval} έναντι ημερήσιων", "",
           f"Ίδιοι κανόνες και όρια ρίσκου, κόστος (spread) {costs.per_side:.2%} ανά πράξη, Capital.com 1:1. "
           f"Τα ωριαία δεδομένα του Yahoo φτάνουν μόνο ~2 χρόνια πίσω, οπότε τα συμπεράσματα είναι πιο αβέβαια "
           f"από το 10ετές τεστ.", ""]
    summary = {}
    for name, (st_, en_) in periods.items():
        out += [f"### {name}", "", HEAD]
        en_s = None if en_ is None else str(en_)
        a = stats(run({s: data[s] for s in symbols}, p, risk, costs, str(st_), en_s, data[market_sym]))
        b = stats(run({s: daily_data[s] for s in symbols}, p, risk, costs, str(st_.normalize()), en_s,
                      daily_data[market_sym]))
        c = buy_hold(daily_data[market_sym], str(st_.normalize()), en_s)
        summary[name] = {interval: a, "1d": b, "buy_hold": c}
        out += [row(f"Κεριά {interval}", a), row("Ημερήσια κεριά (το bot του demo)", b),
                row("Αγορά και κράτηση Nasdaq-100", c), ""]
    path = ROOT / "reports"
    path.mkdir(exist_ok=True)
    (path / f"backtest_{interval}.md").write_text("\n".join(out), encoding="utf-8")
    (path / f"backtest_{interval}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float),
                                                    encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 2 and sys.argv[1] == "--tf":
        main_intraday(sys.argv[2])
    else:
        main()
