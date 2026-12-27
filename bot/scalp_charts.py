"""Οι μέθοδοι του bot/chart_methods.py σε κεριά 5 λεπτών, αγορές και πωλήσεις, με την προσομοίωση του bot/scalp5.py.

Stop της μεθόδου, στόχος 2R, έως 120′, έως 3 συναλλαγές τη μέρα, καμία θέση το βράδυ. ΜΟΝΟ έρευνα.
Εκτέλεση: python -m bot.scalp_charts → reports/scalp_charts.md
"""

from __future__ import annotations

import os

from . import scalp5
from .chart_methods import METHODS, Bars, clean

CACHE: dict = {}


def wrap(fn):
    def strat(m):
        if CACHE.get("m") is not m:
            b = Bars(m["o"], m["h"], m["l"], m["c"], m["day"].map({d: k for k, d in enumerate(m["day"].unique())}))
            CACHE.update(m=m, b=b, f=b.flip(), ok=scalp5._window(m))
        b, f, ok = CACHE["b"], CACHE["f"], CACHE["ok"]
        out = {i: (1, ("level", s), ("r", 2.0), 120) for i, s in clean(b, fn(b)).items() if ok[i]}
        for i, s in clean(f, fn(f)).items():
            if ok[i]:
                if i in out:
                    del out[i]      # σήμα και προς τις δύο πλευρές: καμία συναλλαγή
                else:
                    out[i] = (-1, ("level", -s), ("r", 2.0), 120)
        return out

    strat.__doc__ = fn.__doc__
    return strat


def main() -> None:
    scalp5.ALL_STRATS = {k: (name, wrap(fn), 3) for k, (name, fn) in METHODS.items()}
    scalp5.STRATS = dict(scalp5.ALL_STRATS)
    os.environ["SCALP_OUT"] = os.environ.get("SCALP_OUT", "").strip() or "scalp_charts"
    scalp5.main()


if __name__ == "__main__":
    main()
