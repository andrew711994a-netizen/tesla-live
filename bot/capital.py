"""Πελάτης για το REST API της Capital.com (https://open-api.capital.com)."""

from __future__ import annotations

import re
import time

import requests

URLS = {
    "demo": "https://demo-api-capital.backend-capital.com/api/v1",
    "live": "https://api-capital.backend-capital.com/api/v1",
}


class CapitalError(RuntimeError):
    """Σφάλμα της Capital.com. status: ο κωδικός HTTP, αν υπάρχει. Σε εντολή σημαίνει ΑΓΝΩΣΤΗ έκβαση."""

    def __init__(self, msg: str, status: int | None = None):
        super().__init__(msg)
        self.status = status


class CapitalRejected(CapitalError):
    """Η εντολή σίγουρα ΔΕΝ εκτελέστηκε (ρητή απόρριψη ή αίτημα που δεν έγινε δεκτό)."""


class Capital:
    def __init__(self, api_key: str, identifier: str, password: str, env: str = "demo"):
        if env not in URLS:
            raise CapitalError(f"Άγνωστο περιβάλλον {env!r}")
        self.base = URLS[env]
        self.env = env
        self.s = requests.Session()
        self.s.headers.update({"X-CAP-API-KEY": api_key, "Content-Type": "application/json"})
        self._login(identifier, password)

    # ── βασικά ──
    def _login(self, identifier: str, password: str) -> None:
        r = self.s.post(f"{self.base}/session",
                        json={"identifier": identifier, "password": password, "encryptedPassword": False},
                        timeout=20)
        if r.status_code != 200:
            raise CapitalError(f"Αποτυχία σύνδεσης ({r.status_code}): {self._err_text(r)}", r.status_code)
        cst, token = r.headers.get("CST"), r.headers.get("X-SECURITY-TOKEN")
        if not cst or not token:
            raise CapitalError("Η σύνδεση δεν επέστρεψε κλειδιά συνεδρίας (CST/X-SECURITY-TOKEN)")
        self.s.headers.update({"CST": cst, "X-SECURITY-TOKEN": token})

    def _err_text(self, r) -> str:
        """Στον πραγματικό λογαριασμό μόνο ο κωδικός σφάλματος: το ημερολόγιο είναι δημόσιο."""
        if self.env != "live":
            return r.text[:300]
        try:
            code = str(r.json().get("errorCode") or "")
        except Exception:
            code = ""
        return code if re.fullmatch(r"[A-Za-z_.\-]{1,80}", code) else "σφάλμα"

    def _req(self, method: str, path: str, **kw) -> dict:
        for attempt in range(3):
            r = self.s.request(method, f"{self.base}{path}", timeout=20, **kw)
            if r.status_code == 429:  # όριο αιτημάτων
                time.sleep(1 + attempt)
                continue
            if r.status_code >= 400:
                raise CapitalError(f"{method} {path} → {r.status_code}: {self._err_text(r)}", r.status_code)
            time.sleep(0.15)  # μένουμε κάτω από τα 10 αιτήματα/δευτ.
            return r.json() if r.text else {}
        raise CapitalError(f"{method} {path}: πολλά αιτήματα, δοκίμασε αργότερα", 429)

    # ── λογαριασμός ──
    def account(self) -> dict:
        """Ο λογαριασμός της τρέχουσας σύνδεσης, δηλαδή αυτός που δέχεται τις εντολές."""
        accs = self._req("GET", "/accounts").get("accounts", [])
        current = self._req("GET", "/session").get("accountId")
        acc = (next((a for a in accs if a.get("accountId") == current), None)
               or next((a for a in accs if a.get("preferred")), None)
               or (accs[0] if accs else None))
        if not acc:
            raise CapitalError("Δεν βρέθηκε λογαριασμός")
        b = acc.get("balance", {})
        balance = float(b.get("balance", 0))
        # Στην Capital.com το «balance» περιλαμβάνει ήδη τα κέρδη/ζημιές των ανοιχτών θέσεων
        # (balance = deposit + profitLoss), άρα αυτό είναι η αξία του λογαριασμού.
        return {"currency": acc.get("currency", "USD"), "n_accounts": len(accs),
                "is_current": acc.get("accountId") == current,
                "balance": balance, "pnl": float(b.get("profitLoss", 0)),
                "deposit": float(b.get("deposit", 0)), "available": float(b.get("available", 0)),
                "equity": balance}

    def leverage(self, asset: str = "SHARES") -> int | None:
        prefs = self._req("GET", "/accounts/preferences")
        lv = (prefs.get("leverages") or {}).get(asset)
        if isinstance(lv, dict):
            lv = lv.get("current")
        return int(lv) if lv is not None else None

    # ── αγορές ──
    def market(self, epic: str) -> dict:
        m = self._req("GET", f"/markets/{epic}")
        inst, rules, snap = m.get("instrument", {}), m.get("dealingRules", {}), m.get("snapshot", {})

        def rule(name, default=0.0):
            v = rules.get(name) or {}
            return float(v.get("value", default) or default), v.get("unit", "")

        min_size, _ = rule("minDealSize", 1.0)
        step, _ = rule("minSizeIncrement", 0.0)
        min_stop, min_stop_unit = rule("minStopOrProfitDistance", 0.0)
        return {"epic": epic, "currency": inst.get("currency", "USD"), "name": inst.get("name", epic),
                "min_size": min_size, "size_step": step or min_size,
                "min_stop": min_stop, "min_stop_unit": min_stop_unit,
                "status": snap.get("marketStatus", ""), "bid": snap.get("bid"), "offer": snap.get("offer")}

    def search(self, term: str) -> list[dict]:
        return self._req("GET", "/markets", params={"searchTerm": term}).get("markets", [])

    def prices(self, epic: str, resolution: str, start: str, end: str, max_n: int = 1000) -> list[dict]:
        """Ιστορικά κεριά με bid/ask (MINUTE, MINUTE_5, …). Ημερομηνίες UTC, μορφή YYYY-MM-DDTHH:MM:SS."""
        return self._req("GET", f"/prices/{epic}", params={"resolution": resolution, "max": max_n,
                                                           "from": start, "to": end}).get("prices", [])

    # ── ιστορικό ──
    def activity(self, start: str, end: str | None = None) -> list[dict]:
        """Ενέργειες του λογαριασμού (ανοίγματα, κλεισίματα από stop/στόχο κ.λπ.). Ημερομηνίες UTC, YYYY-MM-DDTHH:MM:SS."""
        params = {"from": start, "detailed": "true"} | ({"to": end} if end else {})
        return self._req("GET", "/history/activity", params=params).get("activities", [])

    def transactions(self, start: str, end: str | None = None) -> list[dict]:
        """Χρηματικές κινήσεις (κέρδη/ζημιές κλεισμένων θέσεων κ.λπ.), στο νόμισμα του λογαριασμού."""
        params = {"from": start} | ({"to": end} if end else {})
        return self._req("GET", "/history/transactions", params=params).get("transactions", [])

    # ── θέσεις ──
    def positions(self) -> list[dict]:
        out = []
        for item in self._req("GET", "/positions").get("positions", []):
            pos, mkt = item.get("position", {}), item.get("market", {})
            out.append({"deal_id": pos.get("dealId"), "epic": mkt.get("epic"),
                        "direction": pos.get("direction"), "size": float(pos.get("size", 0)),
                        "level": float(pos.get("level", 0)), "created": pos.get("createdDateUTC") or pos.get("createdDate"),
                        "stop": pos.get("stopLevel"), "tp": pos.get("profitLevel"),
                        "upl": float(pos.get("upl", 0) or 0), "bid": mkt.get("bid"),
                        "currency": pos.get("currency")})
        return out

    def open(self, epic: str, size: float, stop: float, tp: float, direction: str = "BUY") -> dict:
        """CapitalRejected: σίγουρα δεν άνοιξε. Κάθε άλλο σφάλμα: άγνωστο αν άνοιξε."""
        try:
            ref = self._req("POST", "/positions", json={
                "epic": epic, "direction": direction, "size": size, "guaranteedStop": False,
                "stopLevel": round(stop, 2), "profitLevel": round(tp, 2)}).get("dealReference")
        except CapitalError as e:
            if e.status is not None and 400 <= e.status < 500 and e.status != 408:
                raise CapitalRejected(str(e), e.status) from e
            raise
        return self.confirm(ref)

    def close(self, deal_id: str) -> dict:
        try:
            ref = self._req("DELETE", f"/positions/{deal_id}").get("dealReference")
        except CapitalError as e:
            if e.status not in (404, 405):
                raise
            ref = self._req("DELETE", "/positions", json={"dealId": deal_id}).get("dealReference")
        return self.confirm(ref)

    def confirm(self, ref: str | None) -> dict:
        if not ref:
            raise CapitalError("Δεν επέστρεψε dealReference")
        last = "χωρίς τελική απάντηση"
        for attempt in range(6):
            try:
                c = self._req("GET", f"/confirms/{ref}")
            except CapitalError as e:   # π.χ. 404 αν δεν είναι έτοιμη ακόμα, 429, 5xx: ξαναρωτάμε
                if e.status not in (404, 408, 429) and (e.status or 0) < 500:
                    raise
                c, last = {}, f"σφάλμα {e.status}"
            except requests.RequestException as e:
                c, last = {}, type(e).__name__
            if c.get("dealStatus") == "ACCEPTED":
                return c
            if c.get("dealStatus") == "REJECTED":   # ποτέ ολόκληρη την απάντηση: περιέχει το μέγεθος
                raise CapitalRejected(f"Απορρίφθηκε: {c.get('reason') or c.get('rejectReason') or 'χωρίς αιτία'}")
            time.sleep(1 + attempt / 2)
        raise CapitalError(f"Άγνωστη έκβαση εντολής ({last})")
