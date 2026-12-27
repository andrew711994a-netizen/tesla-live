"""Μέθοδοι γραφήματος που χρησιμοποιούν οι traders, γραμμένες ως σταθεροί κανόνες. ΜΟΝΟ έρευνα.

Κάθε μέθοδος δίνει [(θέση κεριού, stop)] για αγορά, με σήμα στο κλείσιμο του κεριού και μόνο από κεριά που έχουν
κλείσει. Χρησιμοποιεί μόνο διαφορές τιμών σε μονάδες ATR, άρα οι πωλήσεις βγαίνουν με τις τιμές καθρέφτη (Bars.flip).
Κορυφές και πυθμένες (pivots) μετράνε μόνο αφού περάσουν W κεριά. Οι αριθμοί είναι οι συνηθισμένοι ή στρογγυλοί,
χωρίς βελτιστοποίηση πάνω στα δεδομένα.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

W = 3


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def roll(x, n, how):
    return getattr(pd.Series(x).rolling(n), how)().to_numpy()


class Bars:
    """Κεριά και βοηθητικά. seg: αριθμός μέρας στα 5λεπτα (τα κενά της νύχτας δεν μετρούν ως FVG)."""

    def __init__(self, o, h, l, c, seg=None):
        self.o, self.h, self.l, self.c = (np.asarray(x, float) for x in (o, h, l, c))
        self.n = len(self.c)
        self.seg = np.zeros(self.n) if seg is None else np.asarray(seg)
        pc = np.r_[self.c[0], self.c[:-1]]
        tr = np.maximum(self.h - self.l, np.maximum(abs(self.h - pc), abs(self.l - pc)))
        self.atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
        self.e20, self.e50, self.e200 = (ema(self.c, k) for k in (20, 50, 200))
        k = 2 * W + 1
        lo = pd.Series(self.l).rolling(k, center=True).min().to_numpy()
        hi = pd.Series(self.h).rolling(k, center=True).max().to_numpy()
        self.PL, self.PH = np.flatnonzero(self.l == lo), np.flatnonzero(self.h == hi)
        i = np.arange(self.n)
        self.nl = np.searchsorted(self.PL, i - W, side="right")   # πόσοι πυθμένες είναι γνωστοί στο κερί i
        self.nh = np.searchsorted(self.PH, i - W, side="right")
        self.lo20 = pd.Series(self.l).rolling(20).min().to_numpy()

    def flip(self) -> "Bars":
        return Bars(-self.o, -self.l, -self.h, -self.c, self.seg)

    def lows(self, i, k):
        return self.PL[max(0, self.nl[i] - k):self.nl[i]]

    def highs(self, i, k):
        return self.PH[max(0, self.nh[i] - k):self.nh[i]]


def rsi(c, n=14):
    d = np.diff(c, prepend=c[0])
    up = pd.Series(np.maximum(d, 0)).ewm(alpha=1 / n, adjust=False).mean()
    dn = pd.Series(np.maximum(-d, 0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 * up / (up + dn)).fillna(50).to_numpy()


def at(b, mask, stop=None):
    """Σήματα από μάσκα, με stop 2×ATR αν δεν δοθεί άλλο."""
    s = b.c - 2 * b.atr if stop is None else stop
    return [(int(i), float(s[i])) for i in np.flatnonzero(np.nan_to_num(mask).astype(bool))]


def sh(x, k=1):
    y = np.full(len(x), np.nan)
    y[k:] = np.asarray(x, float)[:-k]
    return y


# ── Smart money (όπως στο βίντεο) ──
def smc(b):
    """Πλήρες στήσιμο του βίντεο: σκούπισμα ρευστότητας κάτω από πυθμένα, αλλαγή δομής (CHoCH), κενό FVG στην άνοδο, αγορά στην επιστροφή στο FVG. Stop κάτω από το σκούπισμα."""
    out, swept, armed = [], None, None
    for i in range(30, b.n):
        L = b.lows(i, 1)
        if armed and (b.l[i] < armed["low"] or i - armed["i"] > 20):
            armed = None
        if armed:
            top, bot = armed["fvg"]
            if b.l[i] <= top and b.c[i] > bot:
                out.append((i, armed["low"] - 0.1 * b.atr[i]))
                armed = None
                continue
        if len(L) and b.l[i] < b.l[L[0]] < b.c[i]:
            H = b.highs(i, 1)
            swept = {"i": i, "low": b.l[i], "ref": b.h[H[0]]} if len(H) else None
            continue
        if swept:
            if b.l[i] < swept["low"] or i - swept["i"] > 20:
                swept = None
            elif b.c[i] > swept["ref"]:
                gaps = [k for k in range(swept["i"] + 1, i + 1) if b.l[k] > b.h[k - 2] and b.seg[k] == b.seg[k - 2]]
                if gaps:
                    armed = {"i": i, "low": swept["low"], "fvg": (b.l[gaps[-1]], b.h[gaps[-1] - 2])}
                swept = None
    return out


def fvg(b):
    """Κενό FVG από δυνατό κερί (σώμα ≥ 1 ATR) σε ανοδική τάση, αγορά στην πρώτη επιστροφή μέσα σε 20 κεριά."""
    out = []
    for k in range(50, b.n):
        gap = b.l[k] - b.h[k - 2]
        if gap >= 0.25 * b.atr[k] and b.c[k - 1] - b.o[k - 1] >= b.atr[k - 1] and b.c[k] > b.e50[k] and b.seg[k] == b.seg[k - 2]:
            for i in range(k + 1, min(k + 21, b.n)):
                if b.l[i] <= b.l[k]:
                    if b.c[i] > b.h[k - 2]:
                        out.append((i, b.h[k - 2] - 0.25 * b.atr[i]))
                    break
    return out


def order_block(b):
    """Order block: το τελευταίο πτωτικό κερί πριν από κίνηση που σπάει την προηγούμενη κορυφή, αγορά στην πρώτη επιστροφή μέσα σε 40 κεριά."""
    out, used = [], -1
    for k in range(50, b.n):
        H = b.highs(k, 1)
        if not len(H) or H[0] == used or not (b.c[k] > b.h[H[0]] >= b.c[k - 1]):
            continue
        used = H[0]
        red = [j for j in range(k - 1, max(k - 11, H[0]), -1) if b.c[j] < b.o[j]]
        if not red or b.c[k] - b.l[red[0]] < 1.5 * b.atr[k]:
            continue
        top, bot = b.o[red[0]], b.l[red[0]]
        for i in range(k + 1, min(k + 41, b.n)):
            if b.l[i] <= top:
                if b.c[i] > bot:
                    out.append((i, bot - 0.1 * b.atr[i]))
                break
    return out


def sweep(b):
    """Σκούπισμα και γύρισμα (turtle soup / Wyckoff spring): κάτω από το χαμηλό 20 κεριών και κλείσιμο πάλι από πάνω του."""
    ref = sh(b.lo20, 3)
    return at(b, (b.l < ref) & (b.c > ref) & (b.c > b.o), b.l - 0.1 * b.atr)


def fib(b):
    """Fibonacci 61,8%: άνοδος ≥ 4 ATR, επιστροφή στο 61,8% και ανοδικό κλείσιμο από πάνω. Stop κάτω από το 78,6%."""
    out, used = [], None
    for i in range(50, b.n):
        L, H = b.lows(i, 3), b.highs(i, 1)
        if not len(H):
            continue
        L = [x for x in L if x < H[0]]
        if not L or i - H[0] > 30:
            continue
        a, z = b.l[L[-1]], b.h[H[0]]
        lev = z - 0.618 * (z - a)
        if z - a >= 4 * b.atr[i] and used != H[0] and b.l[i] <= lev < b.c[i] and b.c[i] > b.o[i]:
            out.append((i, z - 0.786 * (z - a) - 0.1 * b.atr[i]))
            used = H[0]
    return out


# ── Κεριά ──
def engulf(b):
    """Ανοδικό engulfing κοντά στο χαμηλό 20 κεριών."""
    o1, c1 = sh(b.o), sh(b.c)
    m = (c1 < o1) & (b.c > o1) & (b.o <= c1) & (b.c - b.o >= 0.5 * b.atr) & (np.minimum(b.l, sh(b.l)) <= b.lo20 + 0.5 * b.atr)
    return at(b, m, np.fmin(b.l, sh(b.l)) - 0.1 * b.atr)


def hammer(b):
    """Σφυρί στο χαμηλό 20 κεριών."""
    body, rng = abs(b.c - b.o), b.h - b.l
    m = (np.minimum(b.o, b.c) - b.l >= 2 * body) & (b.h - np.maximum(b.o, b.c) <= 0.25 * rng) & (rng >= 0.8 * b.atr) & (b.l <= b.lo20)
    return at(b, m, b.l - 0.1 * b.atr)


def morning_star(b):
    """Morning star στο χαμηλό 20 κεριών."""
    o1, c1, o2, c2 = sh(b.o), sh(b.c), sh(b.o, 2), sh(b.c, 2)
    low = np.fmin(b.l, np.fmin(sh(b.l), sh(b.l, 2)))
    m = (o2 - c2 >= 0.6 * b.atr) & (abs(c1 - o1) <= 0.3 * b.atr) & (b.c > (o2 + c2) / 2) & (b.c > b.o) & (low <= b.lo20)
    return at(b, m, low - 0.1 * b.atr)


def soldiers(b):
    """Τρεις λευκοί στρατιώτες: τρία δυνατά ανοδικά κεριά στη σειρά μετά από πτώση."""
    g = (b.c - b.o >= 0.5 * b.atr).astype(float)
    m = (g > 0) & (sh(g) > 0) & (sh(g, 2) > 0) & (b.c > sh(b.c)) & (sh(b.c) > sh(b.c, 2)) & (sh(b.c, 3) < sh(b.e20, 3))
    return at(b, m)


def inside_bar(b):
    """Inside bar και σπάσιμο προς την τάση (EMA20 πάνω από EMA50)."""
    m = (sh(b.h) < sh(b.h, 2)) & (sh(b.l) > sh(b.l, 2)) & (b.c > sh(b.h, 2)) & (b.e20 > b.e50)
    return at(b, m, sh(b.l, 2) - 0.1 * b.atr)


# ── Σχήματα ──
def _breaks(b, i, level):
    return b.c[i] > level >= b.c[i - 1]


def double_bottom(b):
    """Διπλός πυθμένας: δύο χαμηλά έως 0,5 ATR απόσταση, ύψος ≥ 2 ATR, σπάσιμο της λαιμόκοψης. Stop στη μέση."""
    out = []
    for i in range(20, b.n):
        L = b.lows(i, 2)
        if len(L) == 2 and 5 <= L[1] - L[0] <= 60 and i - L[1] <= 30 and abs(b.l[L[0]] - b.l[L[1]]) <= 0.5 * b.atr[i]:
            neck = b.h[L[0]:L[1] + 1].max()
            low = min(b.l[L[0]], b.l[L[1]])
            if neck - low >= 2 * b.atr[i] and _breaks(b, i, neck):
                out.append((i, (neck + low) / 2))
    return out


def inv_hs(b):
    """Ανάποδο κεφάλι και ώμοι: τρεις πυθμένες με χαμηλότερο τον μεσαίο, σπάσιμο της λαιμόκοψης. Stop κάτω από τον δεξή ώμο."""
    out = []
    for i in range(30, b.n):
        L = b.lows(i, 3)
        if len(L) < 3 or L[2] - L[0] > 120 or i - L[2] > 30:
            continue
        x, y, z = b.l[L]
        neck = max(b.h[L[0]:L[1] + 1].max(), b.h[L[1]:L[2] + 1].max())
        if y <= min(x, z) - 0.5 * b.atr[i] and abs(x - z) <= 1.5 * b.atr[i] and _breaks(b, i, neck):
            out.append((i, z - 0.1 * b.atr[i]))
    return out


def flag(b):
    """Ανοδική σημαία: κοντάρι ≥ 4 ATR σε έως 10 κεριά, ξεκούραση 4–12 κεριών έως το μισό του, σπάσιμο προς τα πάνω."""
    out = []
    for i in range(30, b.n):
        t = i - 12 + int(np.argmax(b.h[i - 12:i]))
        if i - t < 4:
            continue
        top, base, low = b.h[t], b.l[t - 10:t + 1].min(), b.l[t + 1:i].min()
        if top - base >= 4 * b.atr[t] and top - low <= 0.5 * (top - base) and _breaks(b, i, b.h[t + 1:i].max()):
            out.append((i, low - 0.1 * b.atr[i]))
    return out


def triangle(b):
    """Ανοδικό τρίγωνο: δύο κορυφές στο ίδιο ύψος (0,3 ATR), ανεβαίνοντες πυθμένες, σπάσιμο προς τα πάνω."""
    out = []
    for i in range(30, b.n):
        H, L = b.highs(i, 2), b.lows(i, 2)
        if len(H) == 2 and len(L) == 2 and H[1] - H[0] >= 5 and i - H[0] <= 80 and L[1] > H[0]:
            if abs(b.h[H[0]] - b.h[H[1]]) <= 0.3 * b.atr[i] and b.l[L[1]] > b.l[L[0]] and _breaks(b, i, b.h[H].max()):
                out.append((i, b.l[L[1]] - 0.1 * b.atr[i]))
    return out


def cup(b):
    """Cup and handle: στρογγυλός πυθμένας 30–130 κεριών βάθους 3–15 ATR, λαβή έως το ένα τρίτο του βάθους, σπάσιμο."""
    out = []
    for i in range(140, b.n):
        rim = b.h[i - 15:i - 3].max()
        if not (b.c[i] > rim >= b.c[i - 1]):
            continue
        a = i - 130 + int(np.argmax(b.h[i - 130:i - 30]))
        r = i - 15 + int(np.argmax(b.h[i - 15:i - 3]))
        m = a + int(np.argmin(b.l[a:r + 1]))
        depth, handle = rim - b.l[m], b.l[r:i].min()
        if (abs(b.h[a] - rim) <= b.atr[i] and 3 * b.atr[i] <= depth <= 15 * b.atr[i]
                and 0.25 <= (m - a) / (r - a) <= 0.75 and rim - handle <= depth / 3):
            out.append((i, handle - 0.1 * b.atr[i]))
    return out


def support(b):
    """Οριζόντια στήριξη: επίπεδο με τουλάχιστον 2 παλιούς πυθμένες (0,3 ATR), άγγιγμα και ανοδικό κλείσιμο."""
    out = []
    for i in range(60, b.n):
        if b.c[i] <= b.o[i]:
            continue
        L = [x for x in b.lows(i, 12) if i - x <= 120]
        near = [x for x in L if abs(b.l[x] - b.l[i]) <= 0.3 * b.atr[i]]
        if len(near) >= 2 and b.c[i - 1] > b.l[near].max() and b.l[near[0]:i].min() >= b.l[near].min() - 0.5 * b.atr[i]:
            out.append((i, min(b.l[i], b.l[near].min()) - 0.25 * b.atr[i]))
    return out


def trendline(b):
    """Ανοδική γραμμή τάσης από τους δύο τελευταίους πυθμένες: άγγιγμα και ανοδικό κλείσιμο."""
    out = []
    for i in range(30, b.n):
        L = b.lows(i, 2)
        if len(L) < 2 or L[1] - L[0] < 8 or i - L[1] < 5 or i - L[1] > 60 or b.l[L[1]] <= b.l[L[0]]:
            continue
        line = b.l[L[1]] + (b.l[L[1]] - b.l[L[0]]) / (L[1] - L[0]) * (i - L[1])
        if abs(b.l[i] - line) <= 0.2 * b.atr[i] and b.c[i] > max(line, b.o[i]):
            out.append((i, line - b.atr[i]))
    return out


def gartley(b):
    """Αρμονικό σχήμα Gartley (XABCD): B στο 55–68% του XA, C στο 38–89% του AB, αγορά στο 78,6% του XA."""
    out, used = [], None
    for i in range(40, b.n):
        L, H = b.lows(i, 2), b.highs(i, 2)
        if len(L) < 2 or len(H) < 2 or not (L[0] < H[0] < L[1] < H[1]) or used == H[1] or i - H[1] > 40:
            continue
        X, A, B, C = b.l[L[0]], b.h[H[0]], b.l[L[1]], b.h[H[1]]
        xa, ab = A - X, A - B
        if xa < 3 * b.atr[i] or ab <= 0:
            continue
        d = A - 0.786 * xa
        if 0.55 <= ab / xa <= 0.68 and 0.38 <= (C - B) / ab <= 0.89 and b.l[i] <= d < b.c[i]:
            out.append((i, X - 0.1 * b.atr[i]))
            used = H[1]
    return out


# ── Δείκτες ──
def divergence(b):
    """Ανοδική απόκλιση RSI: χαμηλότερος πυθμένας στην τιμή, υψηλότερος στον RSI (ο πρώτος κάτω από 35)."""
    r, out = rsi(b.c), []
    for i in range(30, b.n):
        if b.nl[i] == b.nl[i - 1]:
            continue
        L = b.lows(i, 2)
        if len(L) == 2 and L[1] - L[0] <= 60 and b.l[L[1]] < b.l[L[0]] and r[L[0]] < 35 and r[L[1]] > r[L[0]] + 2:
            out.append((i, b.l[L[1]] - 0.1 * b.atr[i]))
    return out


def macd(b):
    """MACD (12, 26, 9) που γυρίζει ανοδικά κάτω από το μηδέν, με την τιμή πάνω από τον EMA200."""
    m = ema(b.c, 12) - ema(b.c, 26)
    d = m - ema(m, 9)
    return at(b, (d > 0) & (sh(d) <= 0) & (m < 0) & (b.c > b.e200))


def stochastic(b):
    """Στοχαστικός (14, 3, 3) που γυρίζει ανοδικά κάτω από το 20, με την τιμή πάνω από τον EMA200."""
    lo, hi = roll(b.l, 14, "min"), roll(b.h, 14, "max")
    k = roll(100 * (b.c - lo) / np.where(hi > lo, hi - lo, np.nan), 3, "mean")
    d = roll(k, 3, "mean")
    return at(b, (k > d) & (sh(k) <= sh(d)) & (sh(k) < 20) & (b.c > b.e200))


def bollinger(b):
    """Bollinger (20, 2): κλείσιμο ξανά μέσα από την κάτω ζώνη."""
    low = roll(b.c, 20, "mean") - 2 * roll(b.c, 20, "std")
    return at(b, (b.c > low) & (sh(b.c) < sh(low)))


def golden(b):
    """Golden cross: ο απλός μέσος 50 περνά πάνω από τον 200."""
    d = roll(b.c, 50, "mean") - roll(b.c, 200, "mean")
    return at(b, (d > 0) & (sh(d) <= 0))


def ema_cross(b):
    """EMA 9 πάνω από EMA 21, με την τιμή πάνω από τον EMA50."""
    d = ema(b.c, 9) - ema(b.c, 21)
    return at(b, (d > 0) & (sh(d) <= 0) & (b.c > b.e50))


def donchian(b):
    """Σπάσιμο υψηλού 55 κεριών (Turtles)."""
    hi = sh(roll(b.h, 55, "max"))
    return at(b, (b.c > hi) & (sh(b.c) <= sh(hi)))


def heikin(b):
    """Heikin Ashi: πρώτο πράσινο κερί χωρίς κάτω ουρά μετά από τουλάχιστον 3 κόκκινα."""
    hc = (b.o + b.h + b.l + b.c) / 4
    ho = np.empty(b.n)
    ho[0] = b.o[0]
    for i in range(1, b.n):
        ho[i] = (ho[i - 1] + hc[i - 1]) / 2
    red = (hc < ho).astype(float)
    return at(b, (hc > ho) & (b.l >= ho) & (sh(red) > 0) & (sh(red, 2) > 0) & (sh(red, 3) > 0))


def psar(b):
    """Parabolic SAR (0,02 / 0,2) που γυρίζει ανοδικά, με την τιμή πάνω από τον EMA200."""
    out, up, af, ep, s = [], True, 0.02, b.h[0], b.l[0]
    for i in range(1, b.n):
        s += af * (ep - s)
        if up:
            s = min(s, b.l[i - 1], b.l[max(i - 2, 0)])
            if b.l[i] < s:
                up, s, ep, af = False, ep, b.l[i], 0.02
            elif b.h[i] > ep:
                ep, af = b.h[i], min(af + 0.02, 0.2)
        else:
            s = max(s, b.h[i - 1], b.h[max(i - 2, 0)])
            if b.h[i] > s:
                up, s, ep, af = True, ep, b.h[i], 0.02
                if b.c[i] > b.e200[i] and i > 200:
                    out.append((i, b.c[i] - 2 * b.atr[i]))
            elif b.l[i] < ep:
                ep, af = b.l[i], min(af + 0.02, 0.2)
    return out


METHODS = {
    "smc": ("Μέθοδος του βίντεο (sweep + CHoCH + FVG)", smc), "fvg": ("FVG", fvg), "ob": ("Order block", order_block),
    "sweep": ("Σκούπισμα ρευστότητας / Wyckoff spring", sweep), "fib": ("Fibonacci 61,8%", fib),
    "engulfd": ("Engulfing σε χαμηλό", engulf), "hammerd": ("Σφυρί", hammer), "mstar": ("Morning star", morning_star),
    "soldiers": ("Τρεις λευκοί στρατιώτες", soldiers), "insided": ("Inside bar", inside_bar),
    "dbottom": ("Διπλός πυθμένας", double_bottom), "invhs": ("Κεφάλι και ώμοι", inv_hs), "flag": ("Σημαία", flag),
    "triangle": ("Τρίγωνο", triangle), "cup": ("Cup and handle", cup), "support": ("Στήριξη", support),
    "trendline": ("Γραμμή τάσης", trendline), "gartley": ("Αρμονικό Gartley", gartley),
    "diverg": ("Απόκλιση RSI", divergence), "macd": ("MACD", macd), "stoch": ("Στοχαστικός", stochastic),
    "boll": ("Bollinger", bollinger), "golden": ("Golden cross", golden), "emacross": ("EMA 9/21", ema_cross),
    "donchian": ("Σπάσιμο 55 κεριών (Turtles)", donchian), "heikin": ("Heikin Ashi", heikin), "psar": ("Parabolic SAR", psar),
}


def clean(b: Bars, sig: list, lo=0.5, hi=4.0) -> dict[int, float]:
    """Ένα σήμα ανά κερί, με ρίσκο ανάμεσα σε lo και hi ATR (πιο κοντινό stop μετακινείται στο lo)."""
    out = {}
    for i, s in sig:
        risk = b.c[i] - s
        if np.isfinite(risk) and 0 < risk <= hi * b.atr[i]:
            out[i] = min(s, b.c[i] - lo * b.atr[i])
    return out
