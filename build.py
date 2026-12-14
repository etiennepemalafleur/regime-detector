#!/usr/bin/env python3
"""Build step for the Regime Detector.

Bundles a curated set of monthly macro/market series (FRED + Yahoo, both keyless)
plus the NBER recession indicator into a single static index.html. The Gaussian
HMM is fit in the browser. Re-run to refresh: `python3 build.py`.
"""
import hashlib
import io
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone

UA = {"User-Agent": "Mozilla/5.0 (regime-detector build)"}
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
CHART = "https://query1.finance.yahoo.com/v8/finance/chart/{}?interval=1mo&range=100y"
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")


def fetch(url):
    cp = os.path.join(CACHE, hashlib.sha256(url.encode()).hexdigest()[:20])
    if os.path.exists(cp) and os.path.getsize(cp) > 50:
        with open(cp, "rb") as fh:
            return fh.read()
    last = None
    for _ in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                data = r.read()
            os.makedirs(CACHE, exist_ok=True)
            with open(cp, "wb") as fh:
                fh.write(data)
            return data
        except Exception as e:
            last = e
            time.sleep(1.5)
    raise last


def ym(s):
    return s[:7]  # YYYY-MM


def fred_monthly(series_id, agg="last"):
    """Return {YYYY-MM: value}. Daily series are aggregated to monthly (mean/last)."""
    txt = fetch(FRED.format(series_id)).decode("utf-8")
    import csv
    rows = list(csv.reader(io.StringIO(txt)))[1:]
    bucket = {}
    for r in rows:
        if len(r) < 2 or r[1] in (".", ""):
            continue
        try:
            v = float(r[1])
        except ValueError:
            continue
        bucket.setdefault(ym(r[0]), []).append(v)
    out = {}
    for k, vs in bucket.items():
        out[k] = vs[-1] if agg == "last" else sum(vs) / len(vs)
    return out


def yahoo_levels(sym):
    d = json.loads(fetch(CHART.format(sym)).decode("utf-8"))["chart"]["result"][0]
    ts, adj = d["timestamp"], d["indicators"]["adjclose"][0]["adjclose"]
    px = {}
    for t, p in zip(ts, adj):
        if p is not None:
            px[datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m")] = p
    return px


def yahoo_returns(sym):
    px = yahoo_levels(sym)
    months = sorted(px)
    return {months[i]: (px[months[i]] / px[months[i - 1]] - 1) * 100 for i in range(1, len(months))}


# NBER recession months (USREC convention). Stable public data — hardcoded so the
# build doesn't depend on a live fetch for the overlay.
NBER_RANGES = [("1980-02", "1980-07"), ("1981-07", "1982-11"), ("1990-07", "1991-03"),
               ("2001-03", "2001-11"), ("2007-12", "2009-06"), ("2020-02", "2020-04")]


def recession_series(start="1980-01", end=None):
    if end is None:
        end = datetime.now(timezone.utc).strftime("%Y-%m")
    rec = set()
    for lo, hi in NBER_RANGES:
        y, m = int(lo[:4]), int(lo[5:7]); ey, em = int(hi[:4]), int(hi[5:7])
        while (y, m) <= (ey, em):
            rec.add("%04d-%02d" % (y, m)); m += 1
            if m > 12: m = 1; y += 1
    out = {}
    y, m = int(start[:4]), int(start[5:7]); ey, em = int(end[:4]), int(end[5:7])
    while (y, m) <= (ey, em):
        k = "%04d-%02d" % (y, m); out[k] = 1 if k in rec else 0; m += 1
        if m > 12: m = 1; y += 1
    return out


def series_list(d):
    ks = sorted(d)
    return ks, [round(d[k], 4) for k in ks]


def yoy(level):
    ks = sorted(level)
    idx = {k: i for i, k in enumerate(ks)}
    out = {}
    for k in ks:
        y, m = int(k[:4]), int(k[5:7])
        prev = "%04d-%02d" % (y - 1, m)
        if prev in level and level[prev] != 0:
            out[k] = (level[k] / level[prev] - 1) * 100
    return out


def change12(level):
    out = {}
    for k in sorted(level):
        y, m = int(k[:4]), int(k[5:7])
        prev = "%04d-%02d" % (y - 1, m)
        if prev in level:
            out[k] = level[k] - level[prev]
    return out


def clip_from(d, start):
    return {k: v for k, v in d.items() if k >= start}


def main():
    series = []

    def add(sid, name, desc, unit, stress, fn, start="1900-01"):
        try:
            data = fn()  # fetched lazily so one failure doesn't abort the build
            dates, vals = series_list(clip_from(data, start))
        except Exception as e:
            sys.stderr.write("  FAIL %s: %s\n" % (sid, e))
            return
        if len(vals) < 60:
            sys.stderr.write("  skip %s (%d pts)\n" % (sid, len(vals)))
            return
        series.append({"id": sid, "name": name, "desc": desc, "unit": unit, "stress": stress,
                       "dates": dates, "values": vals})
        sys.stderr.write("  %-10s %4d pts  %s..%s\n" % (sid, len(vals), dates[0], dates[-1]))

    # stress: "low" = low values are the stressed regime; "high" = high values are stressed
    sys.stderr.write("fetching ...\n")
    # market series (Yahoo) — the reliable core
    add("SP500_RET", "S&P 500 monthly return", "Equity regimes — calm vs turbulent", "%/mo", "low", lambda: yahoo_returns("%5EGSPC"))
    add("VIX", "VIX (volatility index)", "Volatility regimes — low vs high fear", "index", "high", lambda: yahoo_levels("%5EVIX"))
    # macro series (FRED) — included when FRED is reachable, skipped gracefully otherwise
    add("INDPRO_YOY", "Industrial production (YoY)", "Growth regimes — expansion vs contraction", "%", "low", lambda: yoy(fred_monthly("INDPRO")), "1960-01")
    add("UNRATE_CHG", "Unemployment rate (12m change)", "Labor regimes — loosening vs tightening", "pp", "high", lambda: change12(fred_monthly("UNRATE")), "1960-01")
    add("T10Y2Y", "10Y–2Y Treasury spread", "Yield-curve regimes — normal vs inverted", "%", "low", lambda: fred_monthly("T10Y2Y", "mean"))
    add("BAA10Y", "Baa credit spread", "Credit regimes — easy vs stressed", "%", "high", lambda: fred_monthly("BAA10Y", "mean"))

    if not series:
        sys.stderr.write("no series fetched — aborting\n")
        return
    rec = recession_series()
    rdates, rvals = series_list(rec)

    bundle = {"built": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
              "series": series, "recession": {"dates": rdates, "values": [int(v) for v in rvals]}}
    payload = json.dumps(bundle, separators=(",", ":"))
    with open("index.template.html", encoding="utf-8") as f:
        html = f.read().replace("/*__DATA__*/", payload)
    with open("index.html", "w", encoding="utf-8") as f:
        f.write(html)
    sys.stderr.write("wrote index.html (%d KB) — %d series\n" % (len(payload) // 1024, len(series)))


if __name__ == "__main__":
    main()
