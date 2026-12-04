"""Synoptic BI: Florida Bank Financials.

Quarterly call-report data for every FDIC-insured bank headquartered in Florida, from the
FDIC BankFind Suite API (https://api.fdic.gov/banks/financials). No key is needed; if FDIC ever
asks for one, put a free api.data.gov key in FDIC_API_KEY (Render > Environment, or Streamlit secrets).

Drop this file into the app's `pages/` folder. It does not import or change any other Synoptic file.
"""
from __future__ import annotations

import io
import os
from datetime import datetime

import numpy as np
import pandas as pd
import requests
import streamlit as st

API = "https://api.fdic.gov/banks/financials"
TIMEOUT = 40
FIELDS = ("CERT,NAME,CITY,STALP,REPDTE,ASSET,DEP,LNLSNET,NETINC,ROA,ROE,NIMY,EQ,"
          "LNLSDEPR,NCLNLSR,EEFFR")

# What each metric means, which way is "better", and how to show it.
METRICS = {
    "ROA": ("Return on assets", "%", True, "Annualized net income as a share of assets."),
    "ROE": ("Return on equity", "%", True, "Annualized net income as a share of equity."),
    "NIMY": ("Net interest margin", "%", True, "Interest earned minus interest paid, as a share of earning assets."),
    "EEFFR": ("Efficiency ratio", "%", False, "Non-interest expense per dollar of revenue. Lower is better."),
    "LNLSDEPR": ("Loans to deposits", "%", None, "Net loans as a share of deposits. High = fully lent out; low = room to lend."),
    "NCLNLSR": ("Noncurrent loans", "%", False, "Loans 90+ days past due or not accruing, as a share of loans. Lower is better."),
    "EQ_RATIO": ("Equity to assets", "%", True, "Book equity as a share of assets: a simple capital cushion."),
    "ASSET_YOY": ("Asset growth (1 yr)", "%", True, "Change in total assets from the same quarter last year."),
    "DEP_YOY": ("Deposit growth (1 yr)", "%", True, "Change in total deposits from the same quarter last year."),
    "LOAN_YOY": ("Loan growth (1 yr)", "%", True, "Change in net loans from the same quarter last year."),
}
PEERS = [(0, 500e6, "Under $500M"), (500e6, 1e9, "$500M to $1B"), (1e9, 10e9, "$1B to $10B"), (10e9, np.inf, "$10B and up")]


# ------------------------------------------------------------------ data access
def _key() -> str | None:
    try:
        k = st.secrets.get("FDIC_API_KEY")  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001  (no secrets file)
        k = None
    return k or os.environ.get("FDIC_API_KEY") or None


def _get(filters: str, limit: int = 10000, sort_by: str = "ASSET", order: str = "DESC") -> pd.DataFrame:
    params = {"filters": filters, "fields": FIELDS, "limit": limit, "sort_by": sort_by,
              "sort_order": order, "format": "json"}
    key = _key()
    if key:
        params["api_key"] = key
    r = requests.get(API, params=params, timeout=TIMEOUT)
    r.raise_for_status()
    rows = [d.get("data", d) for d in r.json().get("data", [])]
    return pd.DataFrame(rows)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    for c in ("ASSET", "DEP", "LNLSNET", "NETINC", "EQ"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce") * 1000  # FDIC reports $ thousands
    for c in ("ROA", "ROE", "NIMY", "EEFFR", "LNLSDEPR", "NCLNLSR"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["CERT"] = pd.to_numeric(df["CERT"], errors="coerce").astype("Int64")
    df["REPDTE"] = df["REPDTE"].astype(str)
    df["NAME"] = df["NAME"].astype(str).str.title().str.replace(" Na", " NA", regex=False)
    df["CITY"] = df["CITY"].astype(str).str.title()
    df["EQ_RATIO"] = df["EQ"] / df["ASSET"] * 100
    return df


def _quarter_label(repdte: str) -> str:
    d = datetime.strptime(repdte, "%Y%m%d")
    return f"Q{(d.month - 1) // 3 + 1} {d.year} (as of {d:%b} {d.day}, {d.year})"


@st.cache_data(ttl=12 * 3600, show_spinner="Loading FDIC call-report data for Florida banks...")
def load_state(state: str = "FL") -> tuple[pd.DataFrame, str, str | None]:
    """Latest quarter for every bank in the state, plus one-year growth."""
    latest = _get(f"STALP:{state}", limit=1, sort_by="REPDTE")
    if latest.empty:
        raise RuntimeError("FDIC returned no records for this state.")
    rep = str(latest.iloc[0]["REPDTE"])
    cur = _clean(_get(f"STALP:{state} AND REPDTE:{rep}"))
    prior_rep = str(int(rep[:4]) - 1) + rep[4:]
    prev = _clean(_get(f"STALP:{state} AND REPDTE:{prior_rep}"))
    if not prev.empty:
        p = prev.set_index("CERT")[["ASSET", "DEP", "LNLSNET"]].add_suffix("_PREV")
        cur = cur.join(p, on="CERT")
        for a, b in (("ASSET", "ASSET_YOY"), ("DEP", "DEP_YOY"), ("LNLSNET", "LOAN_YOY")):
            cur[b] = (cur[a] / cur[f"{a}_PREV"] - 1) * 100
    else:
        for b in ("ASSET_YOY", "DEP_YOY", "LOAN_YOY"):
            cur[b] = np.nan
        prior_rep = None
    cur["PEER"] = cur["ASSET"].map(peer_of)
    return cur.sort_values("ASSET", ascending=False).reset_index(drop=True), rep, prior_rep


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def load_history(cert: int, quarters: int = 12) -> pd.DataFrame:
    h = _clean(_get(f"CERT:{cert}", limit=quarters, sort_by="REPDTE"))
    if h.empty:
        return h
    h["Quarter"] = pd.to_datetime(h["REPDTE"], format="%Y%m%d")
    return h.sort_values("Quarter")


def peer_of(asset: float) -> str:
    for lo, hi, name in PEERS:
        if lo <= asset < hi:
            return name
    return "Unknown"


# ------------------------------------------------------------------ analysis helpers
def percentile_in(series: pd.Series, value: float, higher_better: bool | None) -> float | None:
    s = series.dropna()
    if s.empty or pd.isna(value):
        return None
    pct = (s < value).mean() * 100 + (s == value).mean() * 50
    return pct if higher_better in (True, None) else 100 - pct


def fmt_money(x: float) -> str:
    if pd.isna(x):
        return "n/a"
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(x) >= div:
            return f"${x / div:,.1f}{suf}"
    return f"${x:,.0f}"


def fmt_pct(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{x:,.2f}%"


def talking_points(bank: pd.Series, peers: pd.DataFrame) -> list[str]:
    """Plain-English observations an ERJ pitch can open with. Facts only, from the data shown."""
    pts = []

    def med(c):
        return peers[c].median()

    if pd.notna(bank.get("DEP_YOY")) and pd.notna(med("DEP_YOY")):
        diff = bank["DEP_YOY"] - med("DEP_YOY")
        word = "in line with" if abs(diff) < 0.5 else ("faster than" if diff > 0 else "slower than")
        pts.append(f"Deposits changed {bank['DEP_YOY']:+.1f}% over the past year, {word} the peer median of "
                   f"{med('DEP_YOY'):+.1f}%. A ZIP-level deposit and small-business map shows where to win share.")
    if pd.notna(bank.get("LNLSDEPR")):
        if bank["LNLSDEPR"] < 75:
            pts.append(f"Loans are only {bank['LNLSDEPR']:.0f}% of deposits (peer median {med('LNLSDEPR'):.0f}%), "
                       "so the bank has room to lend. Synoptic BI can point to ZIP codes with underserved small-business demand.")
        elif bank["LNLSDEPR"] > 95:
            pts.append(f"Loans are {bank['LNLSDEPR']:.0f}% of deposits (peer median {med('LNLSDEPR'):.0f}%), so "
                       "deposit gathering is the constraint. Branch and deposit-share analysis by ZIP fits that need.")
    if pd.notna(bank.get("EEFFR")) and bank["EEFFR"] > med("EEFFR") + 5:
        pts.append(f"The efficiency ratio is {bank['EEFFR']:.0f}% against a peer median of {med('EEFFR'):.0f}%. "
                   "Branch-network analysis (which branches sit in saturated ZIPs) speaks directly to cost.")
    if pd.notna(bank.get("NIMY")) and bank["NIMY"] < med("NIMY") - 0.25:
        pts.append(f"Net interest margin is {bank['NIMY']:.2f}% versus a peer median of {med('NIMY'):.2f}%. "
                   "An economist's rate and deposit-pricing outlook is a natural conversation opener.")
    if pd.notna(bank.get("NCLNLSR")) and bank["NCLNLSR"] > med("NCLNLSR") + 0.5:
        pts.append(f"Noncurrent loans are {bank['NCLNLSR']:.2f}% of loans (peer median {med('NCLNLSR'):.2f}%). "
                   "Local economic and sector risk briefings for the credit committee fit here.")
    if pd.notna(bank.get("ASSET_YOY")) and bank["ASSET_YOY"] > 10:
        pts.append(f"Assets grew {bank['ASSET_YOY']:.0f}% in a year: a fast-growing bank that needs market "
                   "selection for its next branches.")
    if not pts:
        pts.append("Performance is close to peers on most measures. Lead with market growth: where small "
                   "businesses are forming in the bank's counties, and where its branches are or aren't.")
    return pts


# ------------------------------------------------------------------ page
st.set_page_config(page_title="Bank Financials | Synoptic BI", page_icon="🏦", layout="wide")

pw = None
try:
    pw = st.secrets.get("APP_PASSWORD")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pw = None
pw = pw or os.environ.get("APP_PASSWORD")
if pw and not st.session_state.get("bank_fin_ok"):
    st.title("🏦 Bank Financials")
    entered = st.text_input("Password", type="password")
    if entered and entered == pw:
        st.session_state["bank_fin_ok"] = True
        st.rerun()
    elif entered:
        st.error("Wrong password.")
    st.stop()

st.markdown('<div class="ph"><div class="ph-crumb">Synoptic BI · Lenders</div><div class="ph-title">Florida bank profiles</div>'
            '<div class="ph-sub">Quarterly call-report data for every FDIC-insured bank headquartered in Florida, '
            'compared with peers of the same size. Source: FDIC BankFind Suite.</div></div>', unsafe_allow_html=True)

try:
    banks, rep, prior_rep = load_state("FL")
except Exception as exc:  # noqa: BLE001
    st.error(f"Couldn't load FDIC financial data: {exc}")
    st.info("If the message mentions an API key, create a free key at api.data.gov and add it as FDIC_API_KEY "
            "in Render > Environment, then redeploy.")
    st.stop()

st.markdown(f"**Latest quarter:** {_quarter_label(rep)}  ·  **Banks:** {len(banks)}"
            + (f"  ·  Growth compares with {_quarter_label(prior_rep)}" if prior_rep else ""))
if st.button("🔄 Refresh FDIC data"):
    load_state.clear(); load_history.clear(); st.rerun()

tab_over, tab_bank, tab_table, tab_help = st.tabs(["📊 Florida overview", "🔎 Bank profile", "🧮 All banks", "📖 How to read"])

# ---------------- overview
with tab_over:
    k = st.columns(5)
    k[0].metric("Florida banks", f"{len(banks)}")
    k[1].metric("Total assets", fmt_money(banks["ASSET"].sum()))
    k[2].metric("Total deposits", fmt_money(banks["DEP"].sum()))
    k[3].metric("Median ROA", fmt_pct(banks["ROA"].median()))
    k[4].metric("Median deposit growth (1 yr)", fmt_pct(banks["DEP_YOY"].median()))

    st.subheader("Peer groups by size")
    g = banks.groupby("PEER").agg(
        Banks=("CERT", "count"), Assets=("ASSET", "sum"), Deposits=("DEP", "sum"),
        ROA=("ROA", "median"), NIM=("NIMY", "median"), Efficiency=("EEFFR", "median"),
        LoansToDeposits=("LNLSDEPR", "median"), DepositGrowth=("DEP_YOY", "median"),
    ).reindex([p[2] for p in PEERS]).dropna(how="all")
    st.dataframe(g, use_container_width=True, column_config={
        "Assets": st.column_config.NumberColumn("Total assets", format="$%.0f"),
        "Deposits": st.column_config.NumberColumn("Total deposits", format="$%.0f"),
        "ROA": st.column_config.NumberColumn("Median ROA", format="%.2f%%"),
        "NIM": st.column_config.NumberColumn("Median NIM", format="%.2f%%"),
        "Efficiency": st.column_config.NumberColumn("Median efficiency", format="%.1f%%"),
        "LoansToDeposits": st.column_config.NumberColumn("Median loans/deposits", format="%.1f%%"),
        "DepositGrowth": st.column_config.NumberColumn("Median deposit growth", format="%.1f%%"),
    })

    st.subheader("Fastest deposit growth over the past year")
    top = banks.dropna(subset=["DEP_YOY"]).nlargest(15, "DEP_YOY").set_index("NAME")["DEP_YOY"]
    st.bar_chart(top.rename("Deposit growth, 1 year (%)"))
    st.caption("Banks under about $100M can swing sharply; check size before reading much into one bank's growth.")

# ---------------- bank profile
with tab_bank:
    names = banks["NAME"] + " · " + banks["CITY"]
    choice = st.selectbox("Choose a bank", names.tolist(), index=0)
    b = banks.loc[names == choice].iloc[0]
    peers = banks[banks["PEER"] == b["PEER"]]
    st.markdown(f"### {b['NAME']}  \n{b['CITY']}, FL · FDIC cert {b['CERT']} · Peer group: **{b['PEER']}** "
                f"({len(peers)} Florida banks)")
    c = st.columns(4)
    c[0].metric("Total assets", fmt_money(b["ASSET"]),
                None if pd.isna(b.get("ASSET_YOY")) else f"{b['ASSET_YOY']:+.1f}% in 1 yr")
    c[1].metric("Deposits", fmt_money(b["DEP"]),
                None if pd.isna(b.get("DEP_YOY")) else f"{b['DEP_YOY']:+.1f}% in 1 yr")
    c[2].metric("Net loans", fmt_money(b["LNLSNET"]),
                None if pd.isna(b.get("LOAN_YOY")) else f"{b['LOAN_YOY']:+.1f}% in 1 yr")
    c[3].metric("Net income (year to date)", fmt_money(b["NETINC"]))

    st.markdown("#### Versus peers of the same size")
    rows = []
    for m, (label, _, hb, _desc) in METRICS.items():
        if m not in banks:
            continue
        pr = percentile_in(peers[m], b[m], hb)
        rows.append({"Measure": label, "This bank": b[m], "Peer median": peers[m].median(),
                     "Rank vs peers": pr,
                     "Reading": "n/a" if pr is None or hb is None else
                     ("Better than most" if pr >= 75 else "Weaker than most" if pr <= 25 else "Middle of the pack")})
    comp = pd.DataFrame(rows)
    st.dataframe(comp, hide_index=True, use_container_width=True, column_config={
        "This bank": st.column_config.NumberColumn(format="%.2f%%"),
        "Peer median": st.column_config.NumberColumn(format="%.2f%%"),
        "Rank vs peers": st.column_config.ProgressColumn(
            "Rank vs peers", min_value=0, max_value=100, format="%.0f",
            help="0 to 100. Higher means better than more peers (for loans to deposits, simply higher)."),
    })

    st.markdown("#### Talking points for an ERJ Consulting conversation")
    for p in talking_points(b, peers):
        st.markdown(f"- {p}")
    st.caption("Generated from FDIC figures only. Check them against the bank's own reports before quoting.")

    st.markdown("#### Trend, last 12 quarters")
    try:
        h = load_history(int(b["CERT"]))
    except Exception as exc:  # noqa: BLE001
        h = pd.DataFrame()
        st.warning(f"Couldn't load the bank's history: {exc}")
    if not h.empty:
        t1, t2 = st.columns(2)
        with t1:
            st.markdown("**Assets and deposits ($M)**")
            st.line_chart((h.set_index("Quarter")[["ASSET", "DEP"]] / 1e6)
                          .rename(columns={"ASSET": "Assets", "DEP": "Deposits"}))
        with t2:
            st.markdown("**ROA and net interest margin (%)**")
            st.line_chart(h.set_index("Quarter")[["ROA", "NIMY"]].rename(columns={"NIMY": "NIM"}))
        t3, t4 = st.columns(2)
        with t3:
            st.markdown("**Efficiency ratio (%)**")
            st.line_chart(h.set_index("Quarter")[["EEFFR"]].rename(columns={"EEFFR": "Efficiency"}))
        with t4:
            st.markdown("**Loans to deposits (%)**")
            st.line_chart(h.set_index("Quarter")[["LNLSDEPR"]].rename(columns={"LNLSDEPR": "Loans/deposits"}))

# ---------------- table
with tab_table:
    f1, f2 = st.columns([2, 2])
    q = f1.text_input("Search bank or city", placeholder="e.g. Ocean or Tampa")
    peer_pick = f2.multiselect("Peer group", [p[2] for p in PEERS], default=[p[2] for p in PEERS])
    t = banks[banks["PEER"].isin(peer_pick)]
    if q:
        ql = q.lower()
        t = t[t["NAME"].str.lower().str.contains(ql) | t["CITY"].str.lower().str.contains(ql)]
    cols = ["NAME", "CITY", "PEER", "ASSET", "DEP", "LNLSNET", "ROA", "ROE", "NIMY", "EEFFR", "LNLSDEPR",
            "NCLNLSR", "EQ_RATIO", "ASSET_YOY", "DEP_YOY", "LOAN_YOY", "CERT"]
    cc = st.column_config
    st.dataframe(t[cols], hide_index=True, use_container_width=True, height=560, column_config={
        "NAME": cc.TextColumn("Bank", width="medium"), "CITY": "City", "PEER": "Peer group",
        "ASSET": cc.NumberColumn("Assets", format="$%.0f"), "DEP": cc.NumberColumn("Deposits", format="$%.0f"),
        "LNLSNET": cc.NumberColumn("Net loans", format="$%.0f"),
        "ROA": cc.NumberColumn("ROA", format="%.2f%%"), "ROE": cc.NumberColumn("ROE", format="%.2f%%"),
        "NIMY": cc.NumberColumn("NIM", format="%.2f%%"), "EEFFR": cc.NumberColumn("Efficiency", format="%.1f%%"),
        "LNLSDEPR": cc.NumberColumn("Loans/deposits", format="%.1f%%"),
        "NCLNLSR": cc.NumberColumn("Noncurrent loans", format="%.2f%%"),
        "EQ_RATIO": cc.NumberColumn("Equity/assets", format="%.1f%%"),
        "ASSET_YOY": cc.NumberColumn("Asset growth", format="%.1f%%"),
        "DEP_YOY": cc.NumberColumn("Deposit growth", format="%.1f%%"),
        "LOAN_YOY": cc.NumberColumn("Loan growth", format="%.1f%%"),
        "CERT": cc.NumberColumn("FDIC cert", format="%d"),
    })
    buf = io.StringIO()
    t[cols].to_csv(buf, index=False)
    st.download_button("⬇️ Download as CSV", buf.getvalue(), file_name=f"florida_bank_financials_{rep}.csv",
                       mime="text/csv")

# ---------------- help
with tab_help:
    st.markdown("**What this page covers.** Every FDIC-insured bank whose headquarters is in Florida, from the "
                "quarterly call reports banks file with regulators. Banks headquartered elsewhere with Florida "
                "branches (Truist, Bank of America and others) are not included here; their Florida branches still "
                "appear in the Banking tab from the Summary of Deposits.")
    st.markdown("**Measures**")
    for m, (label, _, hb, desc) in METRICS.items():
        st.markdown(f"- **{label}.** {desc}")
    st.markdown("**Peer groups** are by total assets: under $500M, $500M to $1B, $1B to $10B, and $10B and up. "
                "Ranks compare a bank only with Florida banks in its own group.")
    st.markdown("**Things to keep in mind.** Net income is year to date, while ROA and ROE are annualized. Data lags "
                "the quarter end by about two months. Small banks' ratios move a lot from quarter to quarter. Growth "
                "figures include mergers, so a jump can mean an acquisition rather than organic growth.")
