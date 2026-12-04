"""Shared engine for the Macro outlook and Fed decision impact pages.

Data: FRED (needs FRED_API_KEY), IMF DataMapper and World Bank (no key).
Forecasts: AR(1) refit after every release (pandemic months left out), with the model's own
out-of-sample error as the likely range. No trading, no prediction markets.
Not investment advice.
"""
from __future__ import annotations

import math
import os
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import streamlit as st

ET = ZoneInfo("America/New_York")
FRED = "https://api.stlouisfed.org/fred"
COVID = (pd.Timestamp("2020-03-01"), pd.Timestamp("2021-12-31"))
UA = {"User-Agent": "SynopticBI/1.0 (public economic data dashboard)"}


def setting(name: str) -> str:
    val = os.environ.get(name, "")
    if not val:
        try:
            val = str(st.secrets.get(name, "") or "")
        except Exception:  # noqa: BLE001
            val = ""
    return val.strip()


def now_et() -> datetime:
    override = os.environ.get("MQ_NOW")  # testing only
    if override:
        return datetime.fromisoformat(override).replace(tzinfo=ET)
    return datetime.now(ET)


NOW = now_et()
FRED_KEY = setting("FRED_API_KEY")


# ---------------------------------------------------------------- FRED access
def _fred(path, **params):
    params.update(api_key=FRED_KEY, file_type="json")
    r = requests.get(f"{FRED}/{path}", params=params, headers=UA, timeout=15)
    r.raise_for_status()
    return r.json()


def _to_series(obs) -> pd.Series:
    s = pd.Series({pd.Timestamp(o["date"]): float(o["value"]) for o in obs if o["value"] not in (".", "")},
                  dtype=float)
    return s.sort_index()


@st.cache_data(ttl=900, show_spinner=False)
def fred_observations(series: str, start: str, release_token: str) -> pd.Series:
    """release_token changes when a release time passes, which forces a fresh pull."""
    return _to_series(_fred("series/observations", series_id=series, observation_start=start)["observations"])


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def fred_series(series: str, start: str = "2015-01-01") -> pd.Series:
    """Plain history for context series. Raises on failure (callers handle it)."""
    return _to_series(_fred("series/observations", series_id=series, observation_start=start)["observations"])


def safe_series(series: str, start: str = "2015-01-01") -> pd.Series | None:
    if not FRED_KEY:
        return None
    try:
        s = fred_series(series, start)
        return s if len(s) else None
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(ttl=900, show_spinner=False)
def fred_last_updated(series: str, release_token: str):
    info = _fred("series", series_id=series)["seriess"][0]
    ts = pd.Timestamp(info["last_updated"])
    return (ts.tz_convert(ET) if ts.tzinfo else ts.tz_localize(ET)).to_pydatetime()


@st.cache_data(ttl=86400, show_spinner=False)
def fred_release_dates(series: str):
    rid = _fred("series/release", series_id=series)["releases"][0]["id"]
    start = (date.today() - timedelta(days=400)).isoformat()
    out = _fred("release/dates", release_id=rid, realtime_start=start, realtime_end="9999-12-31",
                include_release_dates_with_no_data="true", sort_order="asc", limit=1000)
    return sorted({d["date"] for d in out.get("release_dates", [])})


# ---------------------------------------------------------------- simple transforms for context series
def latest(s: pd.Series | None):
    return (None, None) if s is None or not len(s) else (float(s.iloc[-1]), s.index[-1])


def yoy(s: pd.Series | None) -> pd.Series | None:
    """Year-on-year % change using the observation closest to 12 months earlier (works for gappy series)."""
    if s is None or len(s) < 2:
        return None
    s = s.dropna()
    prior = s.reindex(s.index - pd.DateOffset(years=1), method="nearest", tolerance=pd.Timedelta(days=20))
    out = (s.values / prior.values - 1) * 100
    return pd.Series(out, index=s.index).dropna()


def change_over(s: pd.Series | None, years: float = 1.0):
    """Value now minus value about `years` ago, or None."""
    if s is None or len(s) < 2:
        return None
    then = s[s.index <= s.index[-1] - pd.DateOffset(months=int(12 * years))]
    return None if not len(then) else float(s.iloc[-1] - then.iloc[-1])


def monthly(s: pd.Series | None) -> pd.Series | None:
    return None if s is None else s.resample("MS").mean().dropna()


# ---------------------------------------------------------------- release forecasts
# transform: pct = month-on-month % change; diff_k = monthly change (thousands); level = as published;
#            div1000 = published / 1000. mu0 / sigma0 / reading0 / release0 are used only without FRED.
INDICATORS = [
    {"key": "CPI", "name": "Inflation (CPI, monthly)", "short": "Inflation", "agency": "BLS", "unit": "% m/m",
     "series": "CPIAUCSL", "transform": "pct", "freq": "M", "time": "08:30", "tick": 0.1, "fmt": "%.2f%%",
     "mu0": 0.25, "sigma0": 0.16, "reading0": "0.22%", "release0": "2026-12-10T08:30"},
    {"key": "CORECPI", "name": "Core inflation (CPI ex food & energy)", "short": "Core inflation", "agency": "BLS",
     "unit": "% m/m", "series": "CPILFESL", "transform": "pct", "freq": "M", "time": "08:30", "tick": 0.1,
     "fmt": "%.2f%%", "mu0": 0.29, "sigma0": 0.13, "reading0": "0.30%", "release0": "2026-12-10T08:30"},
    {"key": "PCE", "name": "Core PCE prices (monthly)", "short": "Core PCE", "agency": "BEA", "unit": "% m/m",
     "series": "PCEPILFE", "transform": "pct", "freq": "M", "time": "08:30", "tick": 0.05, "fmt": "%.2f%%",
     "mu0": 0.24, "sigma0": 0.08, "reading0": "0.26%", "release0": "2026-12-19T08:30"},
    {"key": "PPI", "name": "Producer prices (PPI, monthly)", "short": "Producer prices", "agency": "BLS",
     "unit": "% m/m", "series": "PPIFIS", "transform": "pct", "freq": "M", "time": "08:30", "tick": 0.1,
     "fmt": "%.2f%%", "mu0": 0.18, "sigma0": 0.21, "reading0": "0.20%", "release0": "2026-12-11T08:30"},
    {"key": "PAYROLLS", "name": "Jobs added (payrolls)", "short": "Jobs added", "agency": "BLS", "unit": "thousand",
     "series": "PAYEMS", "transform": "diff_k", "freq": "M", "time": "08:30", "tick": 25.0, "fmt": "%+.0fK",
     "mu0": 95.0, "sigma0": 60.0, "reading0": "+64K", "release0": "2027-01-08T08:30"},
    {"key": "UNRATE", "name": "Unemployment rate", "short": "Unemployment", "agency": "BLS", "unit": "%",
     "series": "UNRATE", "transform": "level", "freq": "M", "time": "08:30", "tick": 0.1, "fmt": "%.1f%%",
     "mu0": 4.5, "sigma0": 0.12, "reading0": "4.5%", "release0": "2027-01-08T08:30"},
    {"key": "CLAIMS", "name": "Weekly jobless claims", "short": "Jobless claims", "agency": "DOL", "unit": "thousand",
     "series": "ICSA", "transform": "div1000", "freq": "W", "time": "08:30", "tick": 5.0, "fmt": "%.0fK",
     "mu0": 225.0, "sigma0": 9.0, "reading0": "225K", "release0": "weekly"},
    {"key": "RETAIL", "name": "Retail sales (monthly)", "short": "Retail sales", "agency": "Census", "unit": "% m/m",
     "series": "RSAFS", "transform": "pct", "freq": "M", "time": "08:30", "tick": 0.1, "fmt": "%+.2f%%",
     "mu0": 0.3, "sigma0": 0.5, "reading0": "+0.2%", "release0": "2026-12-16T08:30"},
    {"key": "HOUSING", "name": "Housing starts (annualized)", "short": "Housing starts", "agency": "Census",
     "unit": "million", "series": "HOUST", "transform": "div1000", "freq": "M", "time": "08:30", "tick": 0.04,
     "fmt": "%.3fM", "mu0": 1.33, "sigma0": 0.07, "reading0": "1.31M", "release0": "2026-12-17T08:30"},
    {"key": "JOLTS", "name": "Job openings (JOLTS)", "short": "Job openings", "agency": "BLS", "unit": "million",
     "series": "JTSJOL", "transform": "div1000", "freq": "M", "time": "10:00", "tick": 0.2, "fmt": "%.2fM",
     "mu0": 7.2, "sigma0": 0.25, "reading0": "7.2M", "release0": "2026-12-08T10:00"},
    {"key": "GDP", "name": "GDP growth (quarterly, annualized)", "short": "GDP growth", "agency": "BEA", "unit": "%",
     "series": "A191RL1Q225SBEA", "transform": "level", "freq": "Q", "time": "08:30", "tick": 0.5,
     "fmt": "%+.1f%%", "mu0": 2.1, "sigma0": 1.2, "reading0": "+2.4%", "release0": "2026-12-23T08:30"},
]
BY_KEY = {d["key"]: d for d in INDICATORS}

# FOMC decision days (statement 14:00 ET), federalreserve.gov. 2027 is tentative.
FOMC_DATES = ["2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16",
              "2026-10-28", "2026-12-09", "2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09",
              "2027-07-28", "2027-09-15", "2027-10-27", "2027-12-08"]
# Expected move at the next meeting in basis points (e.g. -25 = a 0.25 pt cut). Set by hand before each
# meeting from the Fed's guidance and economists' surveys; the Fed decision impact page measures
# surprises against it.
FOMC_EXPECTED_BPS = -25.0
FOMC_CUT_CHANCE = None  # optional, e.g. 0.68, shown on the Fed card when set

# Optional consensus for the upcoming period: key -> ("YYYY-MM", value). Ignored for any other period.
CONSENSUS: dict[str, tuple[str, float]] = {}

WINDOW = {"M": 120, "W": 260, "Q": 60}
BACKTEST = {"M": 24, "W": 52, "Q": 12}


def schedule(desk):
    hh, mm = map(int, desk["time"].split(":"))
    days = fred_release_dates(desk["series"])
    stamps = [datetime.fromisoformat(d).replace(hour=hh, minute=mm, tzinfo=ET) for d in days]
    past = [s for s in stamps if s <= NOW]
    future = [s for s in stamps if s > NOW]
    return (past[-1] if past else None), (future[0] if future else None)


def fomc_schedule():
    stamps = [datetime.fromisoformat(d).replace(hour=14, minute=0, tzinfo=ET) for d in FOMC_DATES]
    past = [s for s in stamps if s <= NOW]
    future = [s for s in stamps if s > NOW]
    return (past[-1] if past else None), (future[0] if future else None)


def transform(raw: pd.Series, how: str) -> pd.Series:
    if how == "pct":
        return (raw.pct_change() * 100).dropna()
    if how == "diff_k":
        return raw.diff().dropna()
    if how == "div1000":
        return raw / 1000.0
    return raw


def _ar1(y: pd.Series):
    df = pd.DataFrame({"y": y, "x": y.shift(1)}).dropna()
    df = df[(df.index < COVID[0]) | (df.index > COVID[1])]
    if len(df) < 8:
        return None
    X = np.column_stack([np.ones(len(df)), df["x"].values])
    beta, *_ = np.linalg.lstsq(X, df["y"].values, rcond=None)
    beta[1] = float(np.clip(beta[1], -0.98, 0.98))
    return beta


def fit_and_backtest(y: pd.Series, freq: str):
    w, n_bt = WINDOW[freq], BACKTEST[freq]
    rows = []
    for i in range(max(len(y) - n_bt, 10), len(y)):
        hist = y.iloc[max(0, i - w):i]
        beta = _ar1(hist)
        if beta is None:
            continue
        rows.append({"date": y.index[i], "forecast": beta[0] + beta[1] * hist.iloc[-1], "actual": y.iloc[i],
                     "naive": hist.iloc[-1]})
    bt = pd.DataFrame(rows)
    beta = _ar1(y.iloc[-w:])
    mu = float(beta[0] + beta[1] * y.iloc[-1]) if beta is not None else float(y.iloc[-1])
    if len(bt):
        err = bt["actual"] - bt["forecast"]
        rmse = float(np.sqrt((err ** 2).mean()))
        bt["error"] = err
        bt["inside_range"] = err.abs() <= rmse
    else:
        rmse = float(y.diff().std())
    return mu, rmse, bt


def next_period(last: pd.Timestamp, freq: str) -> pd.Timestamp:
    if freq == "M":
        return last + pd.DateOffset(months=1)
    if freq == "Q":
        return last + pd.DateOffset(months=3)
    return last + pd.Timedelta(days=7)


def period_label(ts: pd.Timestamp, freq: str) -> str:
    if freq == "M":
        return ts.strftime("%b %Y")
    if freq == "Q":
        return f"Q{(ts.month - 1) // 3 + 1} {ts.year}"
    return "week of " + ts.strftime("%b %d")


def consensus_for(key, period: pd.Timestamp, freq):
    entry = CONSENSUS.get(key)
    if not entry or freq not in ("M", "Q"):
        return None
    return entry[1] if entry[0] == period.strftime("%Y-%m") else None


def build_state(desk, model_weight: float = 0.5):
    """Forecast for one release. Never raises."""
    out = {"desk": desk, "auto": False, "status": "Upcoming", "note": "", "consensus": None,
           "backtest": pd.DataFrame(), "history": pd.Series(dtype=float)}
    if FRED_KEY:
        try:
            last_rel, next_rel = schedule(desk)
            token = last_rel.isoformat() if last_rel else "none"
            if last_rel and NOW - last_rel < timedelta(days=1):
                token += f"|{int(NOW.timestamp() // 300)}"  # first day after a release: re-check every 5 min
            raw = fred_observations(desk["series"], "2009-01-01", token)
            updated = fred_last_updated(desk["series"], token)
            y = transform(raw, desk["transform"])
            mu, rmse, bt = fit_and_backtest(y, desk["freq"])
            sigma = max(rmse, desk["tick"] / 4)
            period = next_period(y.index[-1], desk["freq"])
            cons = consensus_for(desk["key"], period, desk["freq"])
            blended = model_weight * mu + (1 - model_weight) * cons if cons is not None else mu
            out.update(auto=True, mu=blended, model_mu=mu, sigma=sigma, consensus=cons, backtest=bt, history=y,
                       period=period_label(period, desk["freq"]), last=float(y.iloc[-1]),
                       reading=f"{desk['fmt'] % y.iloc[-1]} ({period_label(y.index[-1], desk['freq'])})",
                       release=next_rel, last_release=last_rel, updated=updated)
            if last_rel and updated < last_rel and NOW - last_rel < timedelta(days=4):
                out.update(status="Awaiting data",
                           note=f"Released {last_rel:%b %d %H:%M} ET; FRED has not posted it yet. "
                                "The forecast refits as soon as it does.")
            return out
        except Exception as exc:  # noqa: BLE001
            out["note"] = f"Automatic update unavailable ({type(exc).__name__}); using fallback values."

    rel = desk["release0"]
    hh, mm = map(int, desk["time"].split(":"))
    if rel == "weekly":
        days = (3 - NOW.weekday()) % 7
        dt = (NOW + timedelta(days=days)).replace(hour=hh, minute=mm, second=0, microsecond=0)
        dt = dt if dt > NOW else dt + timedelta(days=7)
    else:
        dt = datetime.fromisoformat(rel).replace(tzinfo=ET)
    out.update(mu=desk["mu0"], model_mu=desk["mu0"], sigma=desk["sigma0"], reading=desk["reading0"], last=None,
               period="–", release=dt, last_release=None)
    if dt <= NOW:
        out["status"] = "Released"
        out["note"] = (out["note"] + " " if out["note"] else "") + "Add FRED_API_KEY to update automatically."
    return out


@st.cache_data(ttl=900, show_spinner=False)
def fed_state(token: str):
    """Current target range, last change and meeting calendar. token busts the cache after a meeting."""
    last_m, next_m = fomc_schedule()
    res = {"last_meeting": last_m, "next_meeting": next_m, "upper": None, "lower": None, "last_change_bps": None,
           "auto": False}
    if not FRED_KEY:
        return res
    try:
        up = _to_series(_fred("series/observations", series_id="DFEDTARU", observation_start="2024-01-01")["observations"])
        lo = _to_series(_fred("series/observations", series_id="DFEDTARL", observation_start="2024-01-01")["observations"])
        res.update(upper=float(up.iloc[-1]), lower=float(lo.iloc[-1]), auto=True)
        if last_m is not None:
            before = up[up.index < pd.Timestamp(last_m.date())]
            after = up[up.index >= pd.Timestamp(last_m.date())]
            if len(before) and len(after):
                res["last_change_bps"] = round((float(after.iloc[-1]) - float(before.iloc[-1])) * 100)
    except Exception:  # noqa: BLE001
        pass
    return res


def fed_token() -> str:
    last_m, _ = fomc_schedule()
    tok = last_m.isoformat() if last_m else "none"
    if last_m and NOW - last_m < timedelta(days=1):
        tok += f"|{int(NOW.timestamp() // 300)}"
    return tok


# ---------------------------------------------------------------- IMF and World Bank (no key)
LAC = {"MEX": "Mexico", "BRA": "Brazil", "COL": "Colombia", "DOM": "Dominican Rep.", "HTI": "Haiti",
       "JAM": "Jamaica", "GTM": "Guatemala", "PER": "Peru"}


@st.cache_data(ttl=7 * 86400, show_spinner=False)
def imf_indicator(code: str) -> dict:
    """{iso3: {year: value}} from the IMF World Economic Outlook DataMapper."""
    r = requests.get(f"https://www.imf.org/external/datamapper/api/v1/{code}/" + "/".join(LAC), headers=UA,
                     timeout=25)
    r.raise_for_status()
    vals = (r.json().get("values") or {}).get(code) or {}
    return {iso: vals.get(iso, {}) for iso in LAC}


@st.cache_data(ttl=7 * 86400, show_spinner=False)
def worldbank_remittances() -> dict:
    """{iso3: (year, US$)} latest personal remittances received."""
    r = requests.get("https://api.worldbank.org/v2/country/" + ";".join(LAC)
                     + "/indicator/BX.TRF.PWKR.CD.DT", params={"format": "json", "mrnev": 2, "per_page": 100},
                     headers=UA, timeout=25)
    r.raise_for_status()
    js = r.json()
    rows = js[1] if isinstance(js, list) and len(js) > 1 and js[1] else []
    out: dict = {}
    for rec in rows:
        iso, yr, v = rec.get("countryiso3code"), rec.get("date"), rec.get("value")
        if iso and v is not None:
            out.setdefault(iso, []).append((int(yr), float(v)))
    return {iso: sorted(v)[-2:] for iso, v in out.items()}


# ---------------------------------------------------------------- formatting
def fmt_pct(v, d=1, sign=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{v:+.{d}f}%" if sign else f"{v:.{d}f}%"


def fmt_num(v, d=0, prefix="", suffix=""):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{prefix}{v:,.{d}f}{suffix}"


def card(label: str, value: str, sub: str = "", sub2: str = "") -> str:
    from html import escape
    return (f'<div class="kpi"><div class="kpi-label">{escape(label)}</div>'
            f'<div class="kpi-value">{escape(value)}</div><div class="kpi-sub">{escape(sub)}</div>'
            + (f'<div style="font-size:.78rem;color:#52627a;margin-top:2px">{escape(sub2)}</div>' if sub2 else "")
            + '</div>')


def header(crumb: str, title: str, sub: str = "") -> None:
    """Branded banner (same look as the main app)."""
    from html import escape
    st.markdown(f'<div class="ph"><div class="ph-crumb">Synoptic BI · {escape(crumb)}</div>'
                f'<div class="ph-title">{escape(title)}</div>'
                + (f'<div class="ph-sub">{escape(sub)}</div>' if sub else "") + '</div>', unsafe_allow_html=True)


def plain(text_html: str) -> None:
    st.markdown(f'<div class="plain"><b>In plain English:</b> {text_html}</div>', unsafe_allow_html=True)


def wide(fn, *args, **kwargs):
    try:
        return fn(*args, width="stretch", **kwargs)
    except TypeError:
        return fn(*args, use_container_width=True, **kwargs)
