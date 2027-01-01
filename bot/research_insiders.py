"""Βοηθά να αγοράζουμε ό,τι αγοράζουν στελέχη εταιρειών και πολιτικοί; ΜΟΝΟ έρευνα.

Κανόνες, γραμμένοι πριν από τα αποτελέσματα:
- Στελέχη: αγορές με δικά τους χρήματα στην αγορά (Form 4, κωδικός P) από τα επίσημα αρχεία της SEC, 2016 και μετά.
  I1 = αγορές τουλάχιστον 100.000 $ σε μία μέρα δημοσίευσης · I2 = δύο ή περισσότερα στελέχη μέσα σε 30 μέρες.
- Γερουσιαστές: δημόσιο αρχείο Senate Stock Watcher, ως τον Μάρτιο 2021. P1 = κάθε αγορά μετοχής.
  C1 = αυτό του βίντεο: αγορά και από γερουσιαστή και από στέλεχος μέσα σε 90 μέρες.
- Μετράει η μέρα που ΔΗΜΟΣΙΕΥΤΗΚΕ η αγορά, όχι η μέρα που έγινε. Εμείς αγοράζουμε στο επόμενο άνοιγμα.
- Δύο έξοδοι: «του bot» (stop 2×ATR, στόχος 3×ATR, έως 20 συνεδριάσεις) και «3 μήνες» (63 συνεδριάσεις, χωρίς stop).
- Πλεονέκτημα = αποτέλεσμα μείον την απόδοση όλων των μετοχών της λίστας τις ίδιες μέρες, μετά τα κόστη.
- Περνά αν έχει ≥ 100 συναλλαγές και θετικό πλεονέκτημα σε κάθε τεστ, και p < 0,05 με διόρθωση Holm για όλες τις δοκιμές.
- F = τα σημερινά σήματα του bot, με και χωρίς αγορά στελέχους τις προηγούμενες 90 μέρες.

Δεν αλλάζει τίποτα στο bot. Εκτέλεση: python -m bot.research_insiders → reports/research_insiders.md
"""

from __future__ import annotations

import io
import json
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from .backtest import CONFIG, ROOT, num
from .chart_methods import Bars
from .research_charts import cluster_p, holm, index_levels, trades
from .research_params import OTHER
from .research_systems import FEE, SIDE, TESTS, snapshot
from .strategy import Params, signals

SEC = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{}_form345.zip"
SENATE = "https://raw.githubusercontent.com/timothycarambat/senate-stock-watcher-data/master/aggregate/all_daily_summaries.json"
UA = {"User-Agent": "research-script/1.0"}
NAMES = {"I1": "Στελέχη: αγορά ≥ 100.000 $", "I2": "Στελέχη: 2 ή περισσότερα σε 30 μέρες", "P1": "Γερουσιαστές (ως 3/2021)",
         "C1": "Γερουσιαστής και στέλεχος σε 90 μέρες (βίντεο, ως 3/2021)"}
EXITS = {"S": "του bot", "H": "3 μήνες"}


def parse_sec(raw: bytes) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(raw))
    rd = lambda n, cols: pd.read_csv(z.open(n), sep="\t", usecols=cols, dtype=str, on_bad_lines="skip", quoting=3)
    sub = rd("SUBMISSION.tsv", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERTRADINGSYMBOL"])
    own = rd("REPORTINGOWNER.tsv", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"])
    tr = rd("NONDERIV_TRANS.tsv", ["ACCESSION_NUMBER", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE"])
    tr = tr[tr["TRANS_CODE"] == "P"]
    tr["usd"] = pd.to_numeric(tr["TRANS_SHARES"], errors="coerce") * pd.to_numeric(tr["TRANS_PRICEPERSHARE"], errors="coerce")
    usd = tr.groupby("ACCESSION_NUMBER", as_index=False)["usd"].sum()
    own = own[own["RPTOWNER_RELATIONSHIP"].fillna("").str.contains("Officer|Director", case=False)].drop_duplicates("ACCESSION_NUMBER")
    x = sub[sub["DOCUMENT_TYPE"] == "4"].merge(usd, on="ACCESSION_NUMBER").merge(own, on="ACCESSION_NUMBER")
    sym = x["ISSUERTRADINGSYMBOL"].fillna("").str.upper().str.strip().str.replace(".", "-", regex=False)
    return pd.DataFrame({"d": pd.to_datetime(x["FILING_DATE"], format="%d-%b-%Y", errors="coerce"), "s": sym,
                         "who": x["RPTOWNERCIK"], "usd": x["usd"]}).dropna()


WHY: dict[str, str] = {}


def sec_quarter(q: str) -> pd.DataFrame | None:
    for k in range(4):
        try:
            r = requests.get(SEC.format(q), headers=UA, timeout=90)
            if r.status_code == 200:
                return parse_sec(r.content)
            WHY[q] = f"απάντηση {r.status_code}"
            if r.status_code in (403, 404):
                return None      # άρνηση ή δεν υπάρχει: δεν επιμένουμε
        except requests.RequestException as e:
            WHY[q] = type(e).__name__
        time.sleep(3 * (k + 1))
    return None


def parse_senate(j: list) -> pd.DataFrame:
    rows = []
    for rep in j:
        for t in rep.get("transactions") or []:
            s = re.sub(r"<[^>]+>", "", str(t.get("ticker") or "")).upper().strip().replace(".", "-")
            if "purchase" in str(t.get("type", "")).lower() and s.replace("-", "").isalpha():
                rows.append((rep.get("date_recieved"), s, f"{rep.get('first_name')} {rep.get('last_name')}"))
    x = pd.DataFrame(rows, columns=["d", "s", "who"])
    return x.assign(d=pd.to_datetime(x["d"], format="%m/%d/%Y", errors="coerce")).dropna()


def events(ins: pd.DataFrame, sen: pd.DataFrame, s: str) -> dict[str, list]:
    a, b = ins[ins["s"] == s].sort_values("d"), sen[sen["s"] == s].sort_values("d")
    day = a.groupby("d")["usd"].sum()
    big = list(day[day >= 100_000].index)
    near = lambda x, d, n: x[(x["d"] <= d) & (x["d"] > d - pd.Timedelta(days=n))]
    two = [d for d in a["d"].unique() if near(a, d, 30)["who"].nunique() >= 2]
    sd, ad = sorted(set(b["d"])), sorted(set(a["d"]))
    both = [d for d in sd if len(near(a, d, 90))] + [d for d in ad if len(near(b, d, 90))]
    return {"I1": big, "I2": two, "P1": sd, "C1": sorted(set(both))}


def hold(df, b, idx, io_, ic, n=63) -> list[tuple]:
    out, free = [], 0
    for i in sorted(idx):
        e = i + 1
        if i < free or e + n - 1 >= b.n:
            continue
        j, rk = e + n - 1, 2 * b.atr[i] / b.c[i]
        gross = b.c[j] / b.o[e] - 1
        net = gross - 2 * SIDE - FEE * abs(gross)
        out.append((df.index[e], net / rk, net - (ic[j] / io_[e] - 1), net))
        free = j
    return out


def main() -> None:
    snap = snapshot()
    qs = [f"{y}q{q}" for y in range(2015, 2027) for q in range(1, 5)]
    got = {qs[0]: sec_quarter(qs[0])}
    if got[qs[0]] is not None:
        with ThreadPoolExecutor(3) as ex:
            got |= dict(zip(qs[1:], ex.map(sec_quarter, qs[1:])))
    have = [q for q in qs if got.get(q) is not None]
    sec_ok = len(have) >= 40
    ins = pd.concat([got[q] for q in have]) if sec_ok else pd.DataFrame(
        {"d": pd.Series(dtype="datetime64[ns]"), "s": pd.Series(dtype=str), "who": pd.Series(dtype=str), "usd": pd.Series(dtype=float)})
    sen = parse_senate(requests.get(SENATE, timeout=90).json())
    data = {"A": {s: snap[s] for s in CONFIG["universe"] if s in snap}, "B": {s: snap[s] for s in OTHER if s in snap}}
    raw: dict = {}
    bot: dict = {True: [], False: []}
    for lst, dd in data.items():
        o_, c_ = index_levels(dd)
        for s, df in dd.items():
            b = Bars(df["Open"], df["High"], df["Low"], df["Close"])
            io_, ic = o_.reindex(df.index).to_numpy(), c_.reindex(df.index).to_numpy()
            # μέρα δημοσίευσης → η ίδια ή η προηγούμενη συνεδρίαση· αγορά στο άνοιγμα της επόμενης
            at = lambda ds: sorted({int(i) for i in df.index.searchsorted(pd.DatetimeIndex(ds), side="right") - 1 if i >= 20})
            for k, ds in events(ins, sen, s).items():
                idx = at(ds)
                tr = trades(df, b, {i: b.c[i] - 2 * b.atr[i] for i in idx}, "S", io_, ic)
                # ίδιο μέτρο με το «3 μήνες»: πλεονέκτημα σε % αντί για R
                raw.setdefault((k, "S"), {}).setdefault(lst, []).extend((d, r, x * (n / r) if r else 0.0, n) for d, r, x, n in tr)
                raw.setdefault((k, "H"), {}).setdefault(lst, []).extend(hold(df, b, idx, io_, ic))
            sg = np.flatnonzero(signals(df, Params.from_dict(CONFIG["strategy"]))["long_sig"].fillna(False).to_numpy(bool))
            mine = ins[ins["s"] == s]["d"].to_numpy()
            for t in trades(df, b, {int(i): b.c[i] - 2 * b.atr[i] for i in sg}, "S", io_, ic):
                if t[0] >= pd.Timestamp("2016-01-01"):
                    d = np.datetime64(t[0])
                    bot[bool(((mine < d) & (mine >= d - np.timedelta64(90, "D"))).any())].append(t)
    pc = lambda x: "–" if x != x else ("+" if x >= 0 else "") + num(x * 100) + "%"
    rows, ps = {}, {}
    if not sec_ok:
        raw = {k: v for k, v in raw.items() if k[0] == "P1"}
    for key, by in raw.items():
        parts = {}
        for t, (lst, a, z) in TESTS.items():
            f = pd.DataFrame(by.get(lst, []), columns=["d", "r", "ex", "net"])
            parts[t] = f[(f["d"] >= a) & (f["d"] <= z)]
        al = pd.concat(parts.values())
        rows[key] = {"n": {t: len(f) for t, f in parts.items()}, "ex": {t: float(f["ex"].mean()) for t, f in parts.items()},
                     "all_n": len(al), "net": float(al["net"].mean()), "all_ex": float(al["ex"].mean()),
                     "win": float((al["net"] > 0).mean()), "p": cluster_p(al) if len(al) > 30 else 1.0}
        ps[key] = rows[key]["p"]
    adj = holm(ps)
    out = ["# Αγορές στελεχών και πολιτικών", "", " ".join((__doc__ or "").split("Εκτέλεση")[0].split()), "",
           (f"Δεδομένα SEC: {len(have)} από {len(qs)} τρίμηνα ({have[0]}–{have[-1]}), {len(ins)} αγορές στελεχών σε όλη την αγορά. " if sec_ok else
            f"**Τα αρχεία της SEC για τα στελέχη δεν κατέβηκαν ({len(have)} τρίμηνα· {sorted(set(WHY.values()))}): τα I1, I2, C1 και F δεν μετρήθηκαν.** ") +
           f"Γερουσιαστές: {len(sen)} αγορές, {sen['d'].min():%m/%Y}–{sen['d'].max():%m/%Y}. "
           "T1 = μετοχές του bot 2016–21, T2 = 2022–σήμερα, T3 = άλλες 60 μετοχές 2016–σήμερα.", "",
           "| Σήμα | Έξοδος | Συναλλαγές T1 / T2 / T3 | Κέρδισαν | Μέσο κέρδος | Πλεονέκτημα T1 / T2 / T3 | Συνολικά | p (Holm) | Κρίση |",
           "|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(rows):
        r = rows[key]
        ok = min(r["n"].values()) >= 100 and all(x > 0 for x in r["ex"].values()) and adj[key] < 0.05
        out.append(f"| {NAMES[key[0]]} | {EXITS[key[1]]} | {' / '.join(map(str, r['n'].values()))} | {r['win'] * 100:.0f}% | {pc(r['net'])} | "
                   f"{' / '.join(pc(x) for x in r['ex'].values())} | {pc(r['all_ex'])} | {num(adj[key], 3)} | {'✔ περνά' if ok else '✘'} |")
    if sec_ok:
        out += bot_part(bot)
    out += ["", "Κυβερνητικά συμβόλαια και αγορές βουλευτών δεν δοκιμάστηκαν."]
    (ROOT / "reports" / "research_insiders.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    (ROOT / "reports" / "research_insiders.json").write_text(
        json.dumps({"|".join(k): v for k, v in rows.items()}, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("\n".join(out))


def bot_part(bot: dict) -> list[str]:
    out = ["", "## Τα σήματα του bot, με και χωρίς αγορά στελέχους τις προηγούμενες 90 μέρες", "",
            "| | Σήματα | Κέρδισαν | Μέσο R | Πλεονέκτημα (R) |", "|---|---|---|---|---|"]
    for k, name in ((True, "Με αγορά στελέχους"), (False, "Χωρίς")):
        f = pd.DataFrame(bot[k], columns=["d", "r", "ex", "net"])
        out.append(f"| {name} | {len(f)} | {(f['net'] > 0).mean() * 100:.0f}% | {num(f['r'].mean())} | {num(f['ex'].mean())} |")
    f1, f0 = (pd.DataFrame(bot[k], columns=["d", "r", "ex", "net"]) for k in (True, False))
    w = lambda f, sgn: (sgn * (f["ex"] - f["ex"].mean()) / max(len(f), 1)).groupby(f["d"].dt.to_period("M")).sum()
    se = float(np.sqrt((w(f1, 1).add(w(f0, -1), fill_value=0) ** 2).sum()))
    out += ["", f"Διαφορά: {num(f1['ex'].mean() - f0['ex'].mean())} R (τυπικό σφάλμα {num(se)})."]
    return out


if __name__ == "__main__":
    main()
