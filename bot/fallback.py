"""Εφεδρική πηγή τιμών: όταν το Yahoo δεν δίνει μια πρόσφατη συνεδρίαση, το ημερήσιο κερί φτιάχνεται
από τα κεριά 30 λεπτών της Capital.com (κανονικό ωράριο, μέση τιμή bid/ask).

Μόνο ανάγνωση τιμών, καμία εντολή. Οι τιμές φέρνονται στην κλίμακα του Yahoo με το προηγούμενο κοινό
κλείσιμο, γιατί η Capital.com διαφέρει λίγο (και ο δείκτης της είναι CFD). Ο όγκος δεν συγκρίνεται με του
Yahoo: μπαίνει ο μέσος 20 ημερών, άρα ένα εφεδρικό κερί δεν δίνει ποτέ σήμα διάσπασης με όγκο.

Έλεγχος ακρίβειας απέναντι στο Yahoo: python -m bot.fallback (γράφει reports/fallback.md).
"""

from __future__ import annotations

import pandas as pd

NY = "America/New_York"
FMT = "%Y-%m-%dT%H:%M:%S"
MAX_MISSING = 3      # πάνω από τόσες συνεδριάσεις χωρίς Yahoo: δεν συμπληρώνουμε
MAX_SCALE = 0.03     # τόσο μπορεί να διαφέρει το κοινό κλείσιμο (παραπάνω: split ή λάθος σύμβολο)
MAX_MOVE = 0.35      # μεγαλύτερη κίνηση σε μία μέρα θεωρείται λάθος


def close_minute(day: pd.Timestamp) -> int:
    """Λεπτό κλεισίματος (ώρα Νέας Υόρκης): 13:00 στις μισές μέρες, αλλιώς 16:00."""
    thanksgiving_friday = day.month == 11 and day.weekday() == 4 and 23 <= day.day <= 29
    half = (day.month, day.day) in ((12, 24), (7, 3)) or thanksgiving_friday
    return 780 if half else 960


def parse(rows: list[dict]) -> pd.DataFrame:
    """Κεριά της Capital.com σε μέσες τιμές, με ώρα έναρξης Νέας Υόρκης."""
    recs = []
    for r in rows:
        rec = {"t": r.get("snapshotTimeUTC")}
        for k in ("open", "high", "low", "close"):
            q = r.get(f"{k}Price") or {}
            rec[k.title()] = (q["bid"] + q["ask"]) / 2 if q.get("bid") and q.get("ask") else None
        recs.append(rec)
    df = pd.DataFrame(recs, columns=["t", "Open", "High", "Low", "Close"]).dropna()
    if df.empty:
        return df.set_index("t")
    df["t"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert(NY).dt.tz_localize(None)
    return df.drop_duplicates("t").set_index("t").sort_index().astype(float)


def session_bar(c: pd.DataFrame, day: pd.Timestamp) -> dict | None:
    """Το ημερήσιο κερί μιας συνεδρίασης, μόνο αν υπάρχουν το πρώτο και το τελευταίο μισάωρο και λείπει το πολύ ένα."""
    want = pd.date_range(day + pd.Timedelta(minutes=570), day + pd.Timedelta(minutes=close_minute(day) - 30), freq="30min")
    g = c[c.index.isin(want)]
    if len(g) < len(want) - 1 or g.index[0] != want[0] or g.index[-1] != want[-1]:
        return None
    return {"Open": g["Open"].iloc[0], "High": g["High"].max(), "Low": g["Low"].min(), "Close": g["Close"].iloc[-1]}


def fill(df: pd.DataFrame, c: pd.DataFrame, missing: list[pd.Timestamp]) -> pd.DataFrame:
    """Προσθέτει στο df τις συνεδριάσεις που λείπουν. Αν κάτι δεν στέκει, επιστρέφει το df όπως είναι ως εκεί."""
    for day in sorted(missing):
        past = df[df.index < day]
        if len(past) < 20:
            break
        ref, bar = session_bar(c, past.index[-1]), session_bar(c, day)
        if ref is None or bar is None:
            break
        last = float(past["Close"].iloc[-1])
        scale = last / ref["Close"]
        if abs(scale - 1) > MAX_SCALE or abs(bar["Close"] / ref["Close"] - 1) > MAX_MOVE:
            break
        row = {k: v * scale for k, v in bar.items()} | {"Volume": float(past["Volume"].iloc[-20:].mean())}
        extra = {k: past[k].iloc[-1] for k in df.columns if k not in row}
        df = pd.concat([df, pd.DataFrame([row | extra], index=[day])[list(df.columns)]]).sort_index()
    return df


def get_candles(cap, epic: str, first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    """Κεριά 30 λεπτών από τη μέρα first ως και τη μέρα last (ώρα Νέας Υόρκης)."""
    utc = lambda d, h: (d + pd.Timedelta(hours=h)).tz_localize(NY).tz_convert("UTC").strftime(FMT)
    return parse(cap.prices(epic, "MINUTE_30", utc(first, 9), utc(last, 17), 1000))


# ───────────── Έλεγχος ακρίβειας ─────────────
def main() -> None:
    import os
    from pathlib import Path

    from .capital import Capital
    from .data import daily
    from .live import CONFIG, HISTORY_START, market_holiday
    from .strategy import Params, market_ok, signals

    p, market = Params.from_dict(CONFIG["strategy"]), CONFIG["market_symbol"]
    cap = Capital(os.environ["CAPITAL_API_KEY"], os.environ["CAPITAL_IDENTIFIER"], os.environ["CAPITAL_PASSWORD"], "demo")
    today = pd.Timestamp.now(tz=NY).tz_localize(None).normalize()
    days = [d for d in pd.bdate_range(today - pd.Timedelta(days=24), today - pd.Timedelta(days=1)) if not market_holiday(d)]
    rows, holes, bad = [], {}, []
    for sym, epic in ({market: CONFIG["market_epic"]} | CONFIG["universe"]).items():
        try:
            y = daily(sym, start=HISTORY_START)
            y = y[y.index < today]
            c = pd.concat([get_candles(cap, epic, days[0], days[len(days) // 2]),
                           get_candles(cap, epic, days[len(days) // 2], days[-1])])
            c = c[~c.index.duplicated()]
        except Exception as e:
            bad.append(f"{sym} ({type(e).__name__})")
            continue
        full = signals(y, p)
        ok = market_ok(y, p)
        for d in days[1:]:
            if d not in y.index:
                filled = fill(y[y.index < d], c, [d])
                holes.setdefault(str(d.date()), []).append(filled.index[-1] == d)
                continue
            f = fill(y[y.index < d], c, [d])
            if f.index[-1] != d:
                rows.append({"sym": sym, "d": d, "ok": False})
                continue
            s = signals(f, p).iloc[-1]
            rows.append({"sym": sym, "d": d, "ok": True, "err": f["Close"].iloc[-1] / y.at[d, "Close"] - 1,
                         "buy_y": bool(full.at[d, "long_sig"]), "buy_c": bool(s["long_sig"]),
                         "exit_y": bool(full.at[d, "trend_broken"]), "exit_c": bool(s["trend_broken"]),
                         "mkt": bool(market_ok(f, p).iloc[-1]) == bool(ok.at[d])})
    t = pd.DataFrame(rows)
    g = t[t["ok"]]
    st, ix = g[g["sym"] != market], g[g["sym"] == market]
    q = lambda x: f"διάμεσος {x.abs().median():.3%} · 95% κάτω από {x.abs().quantile(.95):.3%} · μέγιστη {x.abs().max():.3%}"
    out = ["# Εφεδρικές τιμές από την Capital.com: πόσο κοντά είναι στο Yahoo", "",
           f"Τελευταίες {len(days) - 1} συνεδριάσεις έως {days[-1]:%d/%m/%Y}. Κάθε μέρα σαν να έλειπε από το Yahoo. Δεν αλλάζει τίποτα στο bot.", "",
           f"- Συμπληρώθηκαν {len(g)} από {len(t)} κεριά.",
           f"- Απόκλιση κλεισίματος, μετοχές: {q(st['err'])}.",
           f"- Απόκλιση κλεισίματος, Nasdaq-100: {q(ix['err'])}.",
           f"- Φίλτρο αγοράς ίδιο: {int(ix['mkt'].sum())} από {len(ix)} μέρες.",
           f"- Σήματα αγοράς: Yahoo {int(st['buy_y'].sum())} · εφεδρικά {int(st['buy_c'].sum())} · ίδια {int((st['buy_y'] & st['buy_c']).sum())} · "
           f"μόνο στα εφεδρικά {int((~st['buy_y'] & st['buy_c']).sum())}.",
           f"- Έξοδοι τάσης: διαφορετικές σε {int((st['exit_y'] != st['exit_c']).sum())} από {len(st)} μετοχο-μέρες."]
    out += [f"- {d}: λείπει από το Yahoo σε {len(v)} σύμβολα, συμπληρώθηκε σε {sum(v)}." for d, v in sorted(holes.items())]
    if bad:
        out.append(f"- Χωρίς δεδομένα: {', '.join(bad)}.")
    if len(t) > len(g):
        out.append("- Δεν συμπληρώθηκαν: " + ", ".join(f"{r.sym} {r.d:%d/%m}" for r in t[~t["ok"]].head(20).itertuples()) + ".")
    text = "\n".join(out) + "\n"
    (Path(__file__).resolve().parent.parent / "reports" / "fallback.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
