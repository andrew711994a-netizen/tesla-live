"""Έρευνα: βοηθά η «AI γνώμη» (bot/ai_opinion.py) να ξεχωρίσουμε τα καλά από τα κακά σήματα;

Για κάθε σήμα ο Claude λέει «πάμε», «μικρότερα» ή «όχι» και μια πιθανότητα κέρδους (p_win). Εδώ μετράμε αν τα
σήματα που απέρριψε πήγαν πράγματι χειρότερα, με το πραγματικό αποτέλεσμα κάθε σήματος (κάθε σήμα σαν να
αγοράστηκε, R μετά τα κόστη, όπως το εικονικό ημερολόγιο).

ΤΟ ΠΡΟΒΛΗΜΑ: το μοντέλο έχει διαβάσει το ίντερνετ ως περίπου τα μέσα του 2026, άρα για παλιά σήματα μπορεί να
«θυμάται» τι έγινε μετά. Γι' αυτό δύο δείγματα, κανένα με ειδήσεις (ιστορικές ειδήσεις δεν υπάρχουν):
  1. ΑΝΩΝΥΜΟ: 240 τυχαία σήματα 2016 – 06/2026 (μετοχές του bot και οι 60 άγνωστες), χωρίς όνομα μετοχής, χωρίς
     ημερομηνίες, με τις τιμές κλιμακωμένες (κλείσιμο του σήματος = 100). Δεν μπορεί να ξέρει ποια μετοχή είναι.
  2. ΜΕΤΑ ΤΗ ΓΝΩΣΗ ΤΟΥ: όλα τα σήματα από 01/07/2026 και μετά, με όνομα και ημερομηνίες. Καθαρό, αλλά μικρό δείγμα.
Και τα δύο μόνο όταν ήταν ανοιχτό το φίλτρο αγοράς (όπως αγοράζει το bot) και μόνο κλεισμένες συναλλαγές.
Η πραγματική δοκιμή είναι η καθημερινή καταγραφή (journal/ai_opinions.csv, με ειδήσεις)· η αναφορά τη μετρά κι αυτή.

ΚΑΝΟΝΑΣ ΑΠΟΦΑΣΗΣ, γραμμένος πριν τρέξει. «Αμφίβολα» = «μικρότερα» + «όχι». Η γνώμη περνά μόνο αν ισχύουν ΟΛΑ:
  α) ανώνυμο δείγμα: μέσο R των «πάμε» μείον μέσο R των αμφίβολων ≥ 0,10, με p < 0,05 (τεστ αντιμετάθεσης),
  β) δείγμα μετά τη γνώση του: η διαφορά έχει το ίδιο πρόσημο (> 0),
  γ) το p_win συσχετίζεται θετικά με το R (Spearman) και στα δύο δείγματα,
  δ) στο ανώνυμο δείγμα τα «όχι» έχουν μέσο R ≤ 0 (αλλιώς η παράλειψή τους χαρίζει κέρδος, αφού το bot
     συνήθως έχει ελεύθερο χώρο για θέσεις).
Αν περάσει, επόμενο βήμα είναι δοκιμή χαρτοφυλακίου και καταγραφή 30–50 ζωντανών σημάτων πριν οτιδήποτε αλλάξει
στο bot· και τότε μόνο με έγκριση του χρήστη.

Χρειάζεται το secret ANTHROPIC_API_KEY. Κόστος: περίπου 430 κλήσεις (περίπου 15–20 δολάρια)· οι απαντήσεις φυλάσσονται στο
reports/research_ai_cache.json, ώστε μια νέα εκτέλεση να μην ξαναπληρώνει τα ίδια σήματα.
Εκτέλεση: python -m bot.research_ai  → reports/research_ai.md και .json
"""
from __future__ import annotations

import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from . import ai_opinion as ai
from .backtest import CONFIG, Costs, Risk, every_signal, fills, num, pct, run
from .data import load_all
from .research_params import OTHER
from .strategy import Params

ROOT = Path(__file__).resolve().parent.parent
CUTOFF = pd.Timestamp("2026-07-01")      # μετά από αυτή τη μέρα το μοντέλο δεν ξέρει τι έγινε
N_ANON = 240
SEED = 7
N_PERM = 5000
WORKERS = 6
MAX_CALLS = int(os.environ.get("AI_MAX_CALLS", "450"))
CACHE = ROOT / "reports" / "research_ai_cache.json"
ERRORS: list[str] = []
NAMES = {"go": "πάμε", "smaller": "μικρότερα", "no": "όχι"}


def trades_of(data: dict, p: Params, costs: Costs, market: pd.DataFrame, start: str, end: str | None,
              use_filter: bool = True) -> list[dict]:
    rk = CONFIG["risk"]
    risk = every_signal(Risk(rk["risk_per_trade"], use_market_filter=use_filter))
    out = []
    for t in run(data, p, risk, costs, start, end, market, **fills())["trades"]:
        df = data[t["symbol"]]
        k = df.index.get_loc(t["entry_date"])
        if k < 260:
            continue
        out.append({"symbol": t["symbol"], "signal_date": df.index[k - 1], "entry_date": t["entry_date"],
                    "r": float(t["r"]), "done": t["reason"] != "Τέλος"})
    return out


def opinions(items: list[dict], data: dict, market: pd.DataFrame, p: Params, anonymous: bool, cache: dict,
             cl, budget: list[int]) -> None:
    """Συμπληρώνει verdict/p_win σε κάθε σήμα (από την προσωρινή μνήμη ή με νέα κλήση)."""
    mode = "anon" if anonymous else "named"
    todo = []
    for it in items:
        key = f"{mode}|{it['symbol']}|{it['signal_date']:%Y-%m-%d}"
        it["key"] = key
        if key in cache:
            it.update(cache[key])
        elif cl is not None and budget[0] > 0:
            budget[0] -= 1
            todo.append(it)

    def one(it):
        df = data[it["symbol"]]
        df = df[df.index <= it["signal_date"]]
        return it, ai.ask(cl, ai.describe(df, market, p, it["symbol"], anonymous=anonymous))

    with ThreadPoolExecutor(WORKERS) as ex:
        for n, fut in enumerate(as_completed([ex.submit(one, it) for it in todo]), 1):
            try:
                it, g = fut.result()
            except Exception as e:
                print(f"σφάλμα κλήσης: {type(e).__name__}: {e}")
                ERRORS.append(type(e).__name__)
                continue
            cache[it["key"]] = {k: g[k] for k in ("verdict", "p_win", "reason", "model")}
            it.update(cache[it["key"]])
            if n % 20 == 0:
                CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf-8")
                print(f"{mode}: {n}/{len(todo)}")
    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf-8")


def analyse(items: list[dict], seed: int = SEED) -> dict:
    d = pd.DataFrame([i for i in items if "verdict" in i])
    if d.empty:
        return {"n": 0}
    groups = {v: {"n": int((d["verdict"] == v).sum()),
                  "avg_r": float(d.loc[d["verdict"] == v, "r"].mean()) if (d["verdict"] == v).any() else None,
                  "win": float((d.loc[d["verdict"] == v, "r"] > 0).mean()) if (d["verdict"] == v).any() else None}
              for v in ("go", "smaller", "no")}
    go = d["verdict"] == "go"
    out = {"n": int(len(d)), "all_avg_r": float(d["r"].mean()), "groups": groups,
           "diff": None, "p": None, "spearman": None, "applied_avg_r": None}
    if go.any() and (~go).any():
        r = d["r"].values
        g = go.values
        obs = r[g].mean() - r[~g].mean()
        rng = np.random.default_rng(seed)
        perm = np.array([(lambda s: r[s].mean() - r[~s].mean())(rng.permutation(g)) for _ in range(N_PERM)])
        out["diff"], out["p"] = float(obs), float((perm >= obs).mean())
    if d["p_win"].nunique() > 1:
        out["spearman"] = float(d["p_win"].rank().corr(d["r"].rank()))   # Spearman = συσχέτιση των θέσεων κατάταξης
    w = d["verdict"].map({"go": 1.0, "smaller": 0.5, "no": 0.0})
    if w.sum() > 0:   # R ανά μονάδα ρίσκου αν εφαρμοζόταν η γνώμη (όχι = παράλειψη, μικρότερα = μισό ρίσκο)
        out["applied_avg_r"] = float((w * d["r"]).sum() / w.sum())
        out["applied_total_r"] = float((w * d["r"]).sum())
        out["all_total_r"] = float(d["r"].sum())
    return out


def forward(data: dict, p: Params, costs: Costs, market: pd.DataFrame) -> dict:
    """Η καθημερινή καταγραφή: γνώμη κάθε πρωινού σήματος μαζί με το αποτέλεσμά του (όταν κλείσει)."""
    f = ROOT / "journal" / ai.FILE
    if not f.exists():
        return {"n": 0}
    with f.open(encoding="utf-8") as fh:
        log = list(csv.DictReader(fh))
    if not log:
        return {"n": 0}
    start = min(pd.Timestamp(r["date"]) for r in log) - pd.Timedelta(days=7)
    res = {(t["symbol"], t["entry_date"]): t for t in trades_of(data, p, costs, market, str(start.date()), None,
                                                                 use_filter=False)}
    items, pending = [], 0
    for r in log:
        t = res.get((r["symbol"], pd.Timestamp(r["date"])))
        if t is None or not t["done"]:
            pending += 1
            continue
        items.append({"symbol": r["symbol"], "signal_date": t["signal_date"], "r": t["r"],
                      "verdict": r["verdict"], "p_win": float(r["p_win"]), "market_ok": r["market_ok"]})
    out = analyse(items)
    out["logged"], out["pending"] = len(log), pending
    return out


def main() -> None:
    p = Params.from_dict(CONFIG["strategy"])
    costs = Costs(**CONFIG["costs"])
    msym = CONFIG["market_symbol"]
    uni = sorted(set(CONFIG["universe"]) | set(OTHER))
    raw = {}
    for s in uni + [msym]:
        try:
            raw.update(load_all([s]))
        except Exception as e:
            print(f"χωρίς δεδομένα {s}: {e}")
    market = raw.pop(msym)
    data = raw

    old = [t for t in trades_of(data, p, costs, market, "2016-01-01", str((CUTOFF - pd.Timedelta(days=1)).date()))
           if t["done"] and t["signal_date"] < CUTOFF]
    rng = np.random.default_rng(SEED)
    anon = [old[i] for i in sorted(rng.choice(len(old), size=min(N_ANON, len(old)), replace=False))]
    new = [t for t in trades_of(data, p, costs, market, str((CUTOFF - pd.Timedelta(days=7)).date()), None)
           if t["done"] and t["signal_date"] >= CUTOFF]

    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    cl = ai.client()
    budget = [MAX_CALLS]
    opinions(new, data, market, p, False, cache, cl, budget)
    opinions(anon, data, market, p, True, cache, cl, budget)
    A, N, F = analyse(anon), analyse(new), forward({s: data[s] for s in CONFIG["universe"] if s in data}, p, costs, market)

    ok_a = A.get("diff") is not None and A["diff"] >= 0.10 and A["p"] < 0.05
    ok_b = N.get("diff") is not None and N["diff"] > 0
    ok_c = (A.get("spearman") or 0) > 0 and (N.get("spearman") or 0) > 0
    no_r = (A.get("groups") or {}).get("no", {}).get("avg_r")
    ok_d = no_r is None or no_r <= 0
    passed = ok_a and ok_b and ok_c and ok_d
    tick = lambda b: "✅" if b else "❌"

    def table(name: str, a: dict) -> list[str]:
        if not a.get("n"):
            return [f"**{name}:** χωρίς απαντήσεις (λείπει το ANTHROPIC_API_KEY ή δεν υπάρχουν ακόμη σήματα).", ""]
        L = [f"**{name}** — {a['n']} σήματα, μέσο R όλων {num(a['all_avg_r'])}", "",
             "| Γνώμη | Σήματα | Επιτυχία | Μέσο R |", "|---|---|---|---|"]
        for v in ("go", "smaller", "no"):
            g = a["groups"][v]
            L.append(f"| {NAMES[v]} | {g['n']} | {pct(g['win']) if g['win'] is not None else '—'} | "
                     f"{num(g['avg_r']) if g['avg_r'] is not None else '—'} |")
        L.append("")
        if a.get("diff") is not None:
            L.append(f"- «Πάμε» μείον αμφίβολα: **{num(a['diff'])} R** (p = {a['p']:.3f})".replace(".", ","))
        if a.get("spearman") is not None:
            L.append(f"- Συσχέτιση p_win με αποτέλεσμα (Spearman): {a['spearman']:+.2f}".replace(".", ","))
        if a.get("applied_avg_r") is not None:
            L.append(f"- Αν εφαρμοζόταν η γνώμη: μέσο R ανά μονάδα ρίσκου {num(a['applied_avg_r'])} "
                     f"(χωρίς τη γνώμη {num(a['all_avg_r'])}) · σύνολο R {num(a['applied_total_r'])} "
                     f"αντί για {num(a['all_total_r'])}")
        return L + [""]

    md = ["# Έρευνα: «AI γνώμη» για κάθε σήμα του bot", "",
          f"Δεδομένα έως {market.index[-1]:%d/%m/%Y}. Μοντέλο: {ai.MODEL} (effort {ai.EFFORT}). "
          "Κάθε σήμα σαν να αγοράστηκε, R μετά τα κόστη, μόνο κλεισμένες συναλλαγές, μόνο με ανοιχτό φίλτρο αγοράς.", "",
          "**Κανόνας (γραμμένος πριν τρέξει):** α) στο ανώνυμο δείγμα «πάμε» − αμφίβολα ≥ 0,10 R με p < 0,05, "
          "β) ίδιο πρόσημο στα σήματα μετά τη γνώση του μοντέλου, γ) θετική συσχέτιση p_win–R και στα δύο, "
          "δ) τα «όχι» με μέσο R ≤ 0.", ""]
    md += table(f"1. Ανώνυμο δείγμα (2016 – 06/2026, {len(anon)} τυχαία από {len(old)} σήματα)", A)
    md += table(f"2. Μετά τη γνώση του μοντέλου (από {CUTOFF:%d/%m/%Y}, {len(new)} σήματα)", N)
    md += ["## Καθημερινή καταγραφή (με ειδήσεις, ό,τι φίλτρο κι αν ίσχυε)", ""]
    if F.get("logged"):
        md.append(f"Καταγεγραμμένα σήματα: {F['logged']} · ακόμα ανοιχτά ή χωρίς αποτέλεσμα: {F['pending']}.")
        md.append("")
        md += table("Κλεισμένα", F) if F.get("n") else ["Κανένα κλεισμένο ακόμα.", ""]
    else:
        md += ["Δεν υπάρχει ακόμη καταγραφή.", ""]
    if ERRORS:
        md += [f"⚠️ {len(ERRORS)} κλήσεις χωρίς απάντηση ({', '.join(sorted(set(ERRORS)))}).", ""]
    md += ["## Συμπέρασμα", "",
           f"α {tick(ok_a)} · β {tick(ok_b)} · γ {tick(ok_c)} · δ {tick(ok_d)}", "",
           ("Περνά. Επόμενο βήμα: δοκιμή χαρτοφυλακίου και 30–50 ζωντανά σήματα στην καταγραφή· τίποτα δεν αλλάζει "
            "στο bot χωρίς έγκριση.") if passed else
           ("Δεν πέρασε. Η γνώμη μένει μόνο ως καταγραφή· το bot δεν αλλάζει." if A.get("n") else
            "Δεν έτρεξε ακόμη (χρειάζεται το ANTHROPIC_API_KEY στα GitHub Secrets).")]
    out = ROOT / "reports"
    (out / "research_ai.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "research_ai.json").write_text(json.dumps({"data_to": f"{market.index[-1]:%Y-%m-%d}", "passed": passed,
                                                      "anonymous": A, "after_cutoff": N, "forward": F},
                                                     ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
