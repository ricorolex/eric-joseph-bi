"""Synoptic BI: main entry point.

Navigation is grouped in the sidebar (Home, Markets, Lenders, Macro, Deliver, Help & settings).
Each former tab is now its own page. Extra pages in pages/ (Opportunity Engine, Bank Financials,
Macro Quant) are added to the menu automatically when their files exist.
"""
import hmac
import json
import os
from datetime import datetime
from html import escape

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

import banking_ui
import batch_ui
import memo as memo_mod
from ai_assistant import (PURPOSES, DataTools, ai_enabled, brief_model, chat_model, generate_brief,
                          get_client, run_chat)
from data_sources import ALL_SECTORS, load_all, offline, run_diagnostics, secret


def _record_banking_sources(module):
    """Keep the source status of the Banking data so the Data sources page can list it."""
    original = getattr(module, "load_banking", None)
    if original is None or getattr(original, "_records_status", False):
        return

    def wrapped(*args, **kwargs):
        out = original(*args, **kwargs)
        if isinstance(out, dict) and isinstance(out.get("status"), pd.DataFrame):
            st.session_state["_banking_sources"] = out["status"]
        return out
    wrapped._records_status = True
    wrapped.clear = getattr(original, "clear", lambda *a, **k: None)  # keep st.cache_data's .clear() working
    module.load_banking = wrapped


for _m in (banking_ui, batch_ui):
    _record_banking_sources(_m)

st.set_page_config(page_title="Synoptic BI", page_icon="📊", layout="wide", initial_sidebar_state="auto")

NAVY, TEAL, SLATE = "#0b1f3a", "#0e7490", "#64748b"
HERE = os.path.dirname(os.path.abspath(__file__))
try:  # brand mark at the top of the menu (falls back silently if the files are missing)
    st.logo(os.path.join(HERE, "static", "synoptic_logo.svg"), size="large",
            icon_image=os.path.join(HERE, "static", "synoptic_icon.svg"), link="https://ericrolexjoseph.com")
except Exception:  # noqa: BLE001
    pass

st.markdown(
    """
<style>
/* Layout: comfortable on large screens, compact on phones. Fonts and colours come from .streamlit/config.toml. */
.block-container { padding-top: 3rem; padding-bottom: 3rem; max-width: 1320px; }
@media (min-width: 1200px) { html { font-size: 17px; } }
#MainMenu, footer, .stAppDeployButton { visibility: hidden; }

/* Sidebar menu */
[data-testid="stSidebarNav"] a { border-radius: 8px; padding-top: .35rem; padding-bottom: .35rem; }
[data-testid="stSidebarNav"] a[aria-current="page"] { background: rgba(255,255,255,.12); }
[data-testid="stSidebarNav"] a[aria-current="page"] span { font-weight: 600; color: #fff; }
[data-testid="stNavSectionHeader"] { opacity: .7; letter-spacing: .02em; }

/* Branded page header */
.ph { background: linear-gradient(120deg, #0b1f3a 0%, #0e4d64 60%, #0e7490 100%); border-radius: 18px;
      padding: 22px 26px 20px; margin: 0 0 18px 0; color: #fff; box-shadow: 0 8px 24px rgba(11,31,58,.14); }
.ph-crumb { font-size: .74rem; letter-spacing: .14em; text-transform: uppercase; font-weight: 600; color: #7dd3e0;
            margin-bottom: 6px; }
.ph-title { font-size: clamp(1.5rem, 1.1rem + 1.3vw, 2.15rem); font-weight: 700; line-height: 1.2;
            letter-spacing: -.015em; margin: 0 0 6px 0; color: #fff; }
.ph-sub { font-size: 1rem; color: #cfe8ee; max-width: 860px; line-height: 1.5; }
.ph .pill { margin-top: 12px; }
.pill { display:inline-block; padding: 4px 12px; border-radius: 999px; font-size: .8rem; font-weight: 600; margin: 0 6px 6px 0; }
.pill-live { background:#dcfce7; color:#166534; } .pill-sample { background:#fef3c7; color:#92400e; }
.pill-muted { background:rgba(255,255,255,.16); color:#fff; }

/* Password screen */
.hero { background: linear-gradient(120deg, #0b1f3a 0%, #0e4d64 55%, #0e7490 100%); border-radius: 18px;
        padding: 28px 30px; margin-bottom: 20px; color: #fff; }
.hero-title { font-size: clamp(1.8rem, 1.2rem + 2vw, 2.4rem); font-weight: 700; letter-spacing: -.02em; }
.hero-sub { font-size: 1rem; color: #cfe8ee; }

/* Cards */
.kpi { background:#fff; border:1px solid #e1e8f0; border-radius:14px; padding:16px 18px; height: 100%; }
.kpi-label { font-size:.85rem; color:#475569; font-weight:500; line-height: 1.3; }
.kpi-value { font-size: clamp(1.4rem, 1.05rem + 1vw, 1.9rem); font-weight:700; color:#0b1f3a; margin-top:4px;
             line-height: 1.15; overflow-wrap: anywhere; }
.kpi-sub { font-size:.85rem; color:#0e7490; font-weight:500; margin-top: 4px; line-height: 1.35; }
.section-title { font-size:1.15rem; font-weight:700; color:#0b1f3a; margin: 10px 0 4px 0; }
.section-sub { font-size:.92rem; color:#475569; margin-bottom:10px; line-height: 1.45; }
.plain { background:#e8f6f8; color:#0b1f3a; border-radius:12px; padding:14px 16px; font-size:.95rem; line-height:1.55; }
.task-title { font-weight:700; font-size:1.05rem; margin-bottom:4px; color:#0b1f3a; }
.task-sub { font-size:.92rem; color:#475569; line-height: 1.45; min-height: 2.8em; }
.site-footer { text-align:center; color:#94a3b8; font-size:.8rem; margin-top:36px; line-height: 1.5; }

/* Phones and small tablets */
@media (max-width: 640px) {
  .block-container { padding: 3rem .9rem 2.5rem .9rem; }
  .ph-sub { font-size: .95rem; }
  .kpi { padding: 12px 14px; }
  .kpi-label, .kpi-sub { font-size: .8rem; }
  .task-sub { min-height: 0; }
  /* KPI rows: two cards per row instead of one long column */
  [data-testid="stHorizontalBlock"]:has(.kpi) { flex-wrap: wrap; gap: .6rem; }
  [data-testid="stHorizontalBlock"]:has(.kpi) > [data-testid="stColumn"] {
      flex: 1 1 calc(50% - .6rem) !important; min-width: calc(50% - .6rem) !important; width: auto !important; }
  .plain { font-size: .92rem; }
}
</style>
""",
    unsafe_allow_html=True,
)


def page_header(crumb: str, title: str, sub: str = "", extra_html: str = "") -> None:
    """Branded banner used at the top of every page."""
    crumb_txt = "Synoptic BI" + (f" · {crumb}" if crumb and crumb != "Synoptic BI" else "")
    st.markdown(f'<div class="ph"><div class="ph-crumb">{escape(crumb_txt)}</div><div class="ph-title">{escape(title)}</div>'
                + (f'<div class="ph-sub">{escape(sub)}</div>' if sub else "") + extra_html + '</div>',
                unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "") -> str:
    return (f'<div class="kpi"><div class="kpi-label">{escape(label)}</div>'
            f'<div class="kpi-value">{escape(value)}</div><div class="kpi-sub">{escape(sub)}</div></div>')


def gate() -> None:
    """Optional password protection: set APP_PASSWORD in secrets/env to require it."""
    pw = secret("APP_PASSWORD")
    if not pw or st.session_state.get("auth"):
        return
    st.markdown('<div class="hero"><div class="hero-title">Synoptic BI</div>'
                '<div class="hero-sub">Florida market, lending and macro intelligence.</div></div>',
                unsafe_allow_html=True)
    entered = st.text_input("Password", type="password")
    if entered:
        if hmac.compare_digest(entered.encode(), str(pw).encode()):
            st.session_state["auth"] = True
            st.session_state["bank_fin_ok"] = True  # Bank profiles page: don't ask twice
            st.rerun()
        st.error("Incorrect password.")
    st.stop()


gate()

# ------------------------------------------------------------------ data
markets, sector_lq, status, loaded_at = load_all()
n_live = int((status["State"] == "Live").sum())
all_live = n_live == len(status)
status_pills = (
    f'<span class="pill {"pill-live" if all_live else "pill-sample"}">'
    f'{"● All sources live" if all_live else f"● {n_live}/{len(status)} sources live"}</span>'
    f'<span class="pill pill-muted">Updated {escape(str(loaded_at))}</span>'
)

# ------------------------------------------------------------------ market settings (shared by all pages)
PRESETS = {
    "Custom (my own settings)": None,
    "🏦 Banking expansion": {
        "w_lq": 0, "w_gdp": 40, "w_inc": 30, "w_edu": 30, "income_floor": 40000, "bachelor_floor": 15,
        "bk_w1": 20, "bk_w2": 50, "bk_w3": 30,
        "note": "Branches page: 50% under-served gap (businesses per branch), 30% small-business density, 20% volume. "
                "Markets: growth and income weighted. (ZIP-level income growth is not in the data, so GDP growth stands in.)"},
    "💼 Tech / professional hiring": {
        "w_lq": 20, "w_gdp": 30, "w_inc": 0, "w_edu": 50, "income_floor": 30000, "bachelor_floor": 25,
        "note": "50% bachelor's+ attainment, 30% GDP growth, 20% sector concentration. Minimum bachelor's 25%."},
    "💎 Wealth management": {
        "w_lq": 0, "w_gdp": 40, "w_inc": 60, "w_edu": 0, "income_floor": 140000, "bachelor_floor": 0,
        "note": "60% median income (minimum $140k), 40% growth. Population growth is not in the data, so GDP growth "
                "stands in for it."},
}
DEFAULTS = {"preset": "Custom (my own settings)", "sector": ALL_SECTORS[11] if len(ALL_SECTORS) > 11 else ALL_SECTORS[0],
            "income_floor": 40000, "bachelor_floor": 15, "w_lq": 30, "w_gdp": 20, "w_inc": 30, "w_edu": 20}
ss = st.session_state
# Widgets only appear on market pages. Re-assigning keeps their values when another page is open.
for _k, _v in DEFAULTS.items():
    ss[_k] = ss[_k] if _k in ss else _v
for _k in ("bk_w1", "bk_w2", "bk_w3"):
    if _k in ss:
        ss[_k] = ss[_k]


def _apply_preset() -> None:
    cfg = PRESETS.get(ss.get("preset"))
    if cfg:
        for k, v in cfg.items():
            if k != "note":
                ss[k] = v


def market_settings() -> None:
    """Filters and weights, shown in the sidebar on market pages only."""
    sb = st.sidebar
    sb.markdown("### Market settings")
    sb.selectbox("Scoring preset", list(PRESETS), key="preset", on_change=_apply_preset,
                 help="One click sets the filters and weights for a type of buyer. You can still fine-tune them.")
    note = (PRESETS.get(ss.get("preset")) or {}).get("note")
    if note:
        sb.caption(note)
    sb.selectbox("Industry sector", ALL_SECTORS, key="sector")
    sb.slider("Minimum median income ($)", 30000, 150000, step=5000, key="income_floor")
    sb.slider("Minimum bachelor's degree (%)", 0, 50, key="bachelor_floor")
    with sb.expander("Scoring weights", expanded=False):
        st.slider("Sector concentration (LQ)", 0, 100, key="w_lq")
        st.slider("GDP growth", 0, 100, key="w_gdp")
        st.slider("Median income", 0, 100, key="w_inc")
        st.slider("Education (bachelor's+)", 0, 100, key="w_edu")
    if sb.button("Refresh live data", width="stretch"):
        st.cache_data.clear()
        st.rerun()
    sb.caption("Data is cached for 6 hours to stay fast and polite to public APIs.")


selected_sector = ss["sector"]
income_floor, bachelor_floor = ss["income_floor"], ss["bachelor_floor"]
w_lq, w_gdp, w_inc, w_edu = ss["w_lq"], ss["w_gdp"], ss["w_inc"], ss["w_edu"]
weights_zero = (w_lq + w_gdp + w_inc + w_edu) == 0
if weights_zero:  # fall back to equal weights rather than stopping the whole app
    w_lq = w_gdp = w_inc = w_edu = 25
total_w = w_lq + w_gdp + w_inc + w_edu


# ------------------------------------------------------------------ scoring
def norm(s: pd.Series) -> pd.Series:
    filled = s.fillna(s.median()).fillna(0)
    rng = filled.max() - filled.min()
    return (filled - filled.min()) / rng if rng else pd.Series(0.5, index=s.index)


lq_sel = sector_lq.loc[sector_lq["sector"] == selected_sector, ["zip_code", "lq"]]
df = markets.merge(lq_sel, on="zip_code", how="left")
df["highly_educated_pct"] = df["edu_bachelor_pct"] + df["edu_graduate_pct"]
parts = {
    "Sector concentration": (norm(df["lq"]), w_lq),
    "GDP growth": (norm(df["gdp_growth_pct"]), w_gdp),
    "Median income": (norm(df["median_income"]), w_inc),
    "Education": (norm(df["highly_educated_pct"]), w_edu),
}
for name, (series, w) in parts.items():
    df[f"c_{name}"] = series * w / total_w * 100
df["BI_Score"] = df[[f"c_{n}" for n in parts]].sum(axis=1)

view = (
    df[(df["median_income"] >= income_floor) & (df["edu_bachelor_pct"] >= bachelor_floor)]
    .sort_values("BI_Score", ascending=False)
    .reset_index(drop=True)
    .copy()
)
view.insert(0, "rank", view.index + 1)
top = view.iloc[0] if not view.empty else None

# Read-only data tools the AI can query. Race/ethnicity columns are never passed to it.
filters_state = {"min_median_income": income_floor, "min_bachelors_only_pct": bachelor_floor}
weights_pct = {"sector_concentration": round(w_lq / total_w * 100), "gdp_growth": round(w_gdp / total_w * 100),
               "median_income": round(w_inc / total_w * 100), "education": round(w_edu / total_w * 100)}
ai_tools = DataTools(
    scored=df, sector_lq=sector_lq, sector=selected_sector, passing_cities=list(view["city"]),
    filters=filters_state, weights_pct=weights_pct, sources=status[["Source", "State"]].to_dict("records"),
)
ai_tools.attach_banking(ss.get("banking_ctx"))


def market_warnings() -> bool:
    """Warnings shared by market pages. Returns False when no market matches the filters."""
    if not all_live:
        samples = ", ".join(status.loc[status["State"] != "Live", "Source"])
        missing = [k for k in ("CENSUS_API_KEY", "BEA_API_KEY") if not secret(k)]
        tip = (f" Missing keys: {', '.join(missing)} (both are free). Add them in Secrets, then click Refresh live data."
               if missing else " Open Data sources and run the connection check to see exactly what failed.")
        st.warning(f"Sample data in use for: {samples}. Rankings are illustrative until those sources are live." + tip)
    if weights_zero:
        st.info("All scoring weights are zero, so equal weights are used. Set at least one weight in the sidebar.")
    if view.empty:
        st.warning("No markets match your filters. Lower the income or education minimums in the sidebar.")
        return False
    return True


def settings_line() -> None:
    st.caption(f"Sector: {selected_sector} · Income ≥ ${income_floor:,} · Bachelor's ≥ {bachelor_floor}% · "
               f"Weights: concentration {weights_pct['sector_concentration']}%, growth {weights_pct['gdp_growth']}%, "
               f"income {weights_pct['median_income']}%, education {weights_pct['education']}%. Change these in the sidebar.")


# ================================================================== PAGES
def page_home() -> None:
    page_header("Florida market intelligence", "What do you want to do today?",
                "Market, lending and macro intelligence for Florida and Latin America. Pick a task below, or ask a "
                "question in plain English.", f"<div>{status_pills}</div>")
    if MISSING_PAGES:
        st.warning("These pages are not in the repo yet, so they are hidden from the menu: "
                   + "; ".join(MISSING_PAGES) + ". Upload them into a folder named `pages` next to app.py.")
    if not os.path.exists(os.path.join(HERE, "macro_core.py")) and "macro" in P:
        st.error("macro_core.py is missing from the main folder, so the Macro pages cannot load.")

    with st.form("home_ask", clear_on_submit=True, border=False):
        a1, a2 = st.columns([5, 1], vertical_alignment="bottom")
        q = a1.text_input("Ask Synoptic a question", max_chars=500,
                          placeholder="e.g. Which ZIPs have many small businesses but few bank branches?")
        asked = a2.form_submit_button("Ask", type="primary", width="stretch")
    if asked and q.strip():
        ss["pending_q"] = q.strip()
        st.switch_page(P["ask"])
    st.write("")

    tasks = [
        ("finder", "Find the best markets", "Rank Florida markets on growth, income, education and industry."),
        ("branches", "Plan bank branches", "See branches, deposits and under-served small-business areas."),
        ("profiles", "Size up a bank", "Financials, peers and talking points for one bank."),
        ("compare", "Compare markets", "Put up to four markets side by side."),
        ("macro", "Check the macro outlook", "Forecasts for the US, Florida and Latin America."),
        ("fed", "See what the Fed means for you", "How a rate decision feeds through to rates, spending and credit."),
        ("memos", "Build a memo or brief", "Turn the current view into a Word or PDF memo."),
    ]
    tasks = [t for t in tasks if t[0] in P]
    for i in range(0, len(tasks), 3):
        cols = st.columns(3)
        for c, (key, title, sub) in zip(cols, tasks[i:i + 3]):
            with c.container(border=True):
                st.markdown(f'<div class="task-title">{escape(title)}</div><div class="task-sub">{escape(sub)}</div>',
                            unsafe_allow_html=True)
                st.page_link(P[key], label="Open", icon=":material/arrow_forward:")

    st.write("")
    st.markdown('<div class="section-title">At a glance</div>', unsafe_allow_html=True)
    if top is not None:
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(kpi("Top market", str(top["city"]), f'Score {top["BI_Score"]:.0f} / 100'), unsafe_allow_html=True)
        k2.markdown(kpi("Markets matching", f"{len(view)} of {len(df)}", selected_sector.split(" (")[0]),
                    unsafe_allow_html=True)
        k3.markdown(kpi("Avg median income", f'${view["median_income"].mean():,.0f}', "across matching markets"),
                    unsafe_allow_html=True)
        k4.markdown(kpi("Avg GDP growth", f'{view["gdp_growth_pct"].mean():.1f}%', "county-level"),
                    unsafe_allow_html=True)
        st.caption("Based on your current market settings. Open Find the best markets to change them.")
    else:
        st.info("No markets match the current settings. Open Find the best markets to adjust them.")


def page_finder() -> None:
    market_settings()
    page_header("Markets", "Market finder", "Which Florida markets fit best? Bigger, darker circles score higher.")
    if not market_warnings():
        return
    settings_line()
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("Top market", str(top["city"]), f'Score {top["BI_Score"]:.0f} / 100'), unsafe_allow_html=True)
    k2.markdown(kpi("Markets matching", f"{len(view)} of {len(df)}", selected_sector.split(" (")[0]),
                unsafe_allow_html=True)
    k3.markdown(kpi("Avg median income", f'${view["median_income"].mean():,.0f}', "across matching markets"),
                unsafe_allow_html=True)
    k4.markdown(kpi("Avg GDP growth", f'{view["gdp_growth_pct"].mean():.1f}%', "county-level"), unsafe_allow_html=True)
    st.write("")

    c_map, c_rank = st.columns([6, 5], gap="large")
    with c_map:
        st.markdown('<div class="section-title">Opportunity map</div>'
                    '<div class="section-sub">Hover a circle for details.</div>', unsafe_allow_html=True)
        m = view.copy()
        t = (m["BI_Score"] / 100).clip(0, 1)
        low, high = np.array([186, 220, 228]), np.array([11, 31, 58])
        m["color"] = [[int(v) for v in (low + (high - low) * x)] + [215] for x in t]
        m["radius"] = 5000 + m["BI_Score"] * 650
        m["score_txt"] = m["BI_Score"].map("{:.0f}".format)
        m["income_txt"] = m["median_income"].map("${:,.0f}".format)
        layer = pdk.Layer(
            "ScatterplotLayer", data=m[["city", "county", "longitude", "latitude", "color", "radius",
                                        "score_txt", "income_txt"]],
            get_position="[longitude, latitude]", get_fill_color="color", get_radius="radius",
            pickable=True, stroked=True, get_line_color=[255, 255, 255], line_width_min_pixels=1.5,
        )
        st.pydeck_chart(pdk.Deck(
            layers=[layer], initial_view_state=pdk.ViewState(latitude=28.1, longitude=-82.4, zoom=5.3),
            tooltip={"html": "<b>{city}</b> · {county}<br/>Score {score_txt} · Income {income_txt}",
                     "style": {"backgroundColor": NAVY, "color": "white"}},
        ), height=500)

    with c_rank:
        st.markdown('<div class="section-title">Ranking</div>'
                    '<div class="section-sub">Weighted score of concentration, growth, income and education.</div>',
                    unsafe_allow_html=True)
        chart = (
            alt.Chart(view).mark_bar(cornerRadiusEnd=5, height=18)
            .encode(
                x=alt.X("BI_Score:Q", title=None, scale=alt.Scale(domain=[0, 100])),
                y=alt.Y("city:N", sort="-x", title=None),
                color=alt.Color("BI_Score:Q", scale=alt.Scale(range=["#a5d8d4", TEAL, NAVY]), legend=None),
                tooltip=[alt.Tooltip("city:N"), alt.Tooltip("BI_Score:Q", format=".1f", title="Score")],
            ).properties(height=max(260, 30 * len(view)))
        )
        st.altair_chart(chart, width="stretch")

    st.divider()
    st.markdown('<div class="section-title">Market spotlight</div>'
                '<div class="section-sub">Pick a market to see what is driving its score.</div>', unsafe_allow_html=True)
    pick = st.selectbox("Market", view["city"], label_visibility="collapsed")
    row = view[view["city"] == pick].iloc[0]
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Rank", f'#{int(row["rank"])} of {len(view)}')
    s2.metric("Score", f'{row["BI_Score"]:.0f}')
    s3.metric("Median income", f'${row["median_income"]:,.0f}')
    s4.metric("GDP growth", "n/a" if pd.isna(row["gdp_growth_pct"]) else f'{row["gdp_growth_pct"]:.1f}%')
    s5.metric("Bachelor's+", f'{row["highly_educated_pct"]:.0f}%')
    contrib = pd.DataFrame({"Component": list(parts), "Points": [row[f"c_{n}"] for n in parts]})
    bars = (alt.Chart(contrib).mark_bar(cornerRadiusEnd=5, color=TEAL, height=22)
            .encode(x=alt.X("Points:Q", title="Points contributed to score"),
                    y=alt.Y("Component:N", sort=None, title=None),
                    tooltip=["Component", alt.Tooltip("Points:Q", format=".1f")]).properties(height=150))
    st.altair_chart(bars, width="stretch")
    best = max(parts, key=lambda n: row[f"c_{n}"])
    st.markdown(f'<div class="plain"><b>In plain English:</b> {escape(str(pick))} ranks #{int(row["rank"])} of '
                f'{len(view)}. Its biggest strength in this scoring is <b>{escape(best.lower())}</b>.</div>',
                unsafe_allow_html=True)


def page_table() -> None:
    market_settings()
    page_header("Markets", "Market table", "Search, switch views, sort and download. Click a column header to re-sort.")
    if not market_warnings():
        return
    settings_line()
    f1, f2, f3 = st.columns([3, 3, 3])
    query = f1.text_input("Search city or county", placeholder="e.g. Tampa or Broward")
    view_name = f2.radio("View", ["Summary", "Economy", "Education", "Demographics", "Everything"], horizontal=True)
    sort_by = f3.selectbox("Sort by", ["Opportunity score", "Median income", "GDP growth", "Bachelor's+ %",
                                       "City (A–Z)"])
    mx = view.copy()
    if query:
        q = query.lower()
        mx = mx[mx["city"].str.lower().str.contains(q) | mx["county"].str.lower().str.contains(q)]
    sort_map = {"Opportunity score": ("BI_Score", False), "Median income": ("median_income", False),
                "GDP growth": ("gdp_growth_pct", False), "Bachelor's+ %": ("highly_educated_pct", False),
                "City (A–Z)": ("city", True)}
    col, asc = sort_map[sort_by]
    mx = mx.sort_values(col, ascending=asc)
    VIEWS = {
        "Summary": ["rank", "city", "county", "BI_Score", "median_income", "gdp_growth_pct", "highly_educated_pct", "lq"],
        "Economy": ["city", "county", "median_income", "gdp_growth_pct", "lq", "BI_Score"],
        "Education": ["city", "edu_associate_pct", "edu_bachelor_pct", "edu_graduate_pct", "highly_educated_pct"],
        "Demographics": ["city", "county", "race_white_pct", "race_black_pct", "race_asian_pct", "race_hispanic_latino_pct"],
        "Everything": ["rank", "city", "county", "zip_code", "BI_Score", "lq", "median_income", "gdp_growth_pct",
                       "edu_associate_pct", "edu_bachelor_pct", "edu_graduate_pct", "highly_educated_pct",
                       "race_white_pct", "race_black_pct", "race_asian_pct", "race_hispanic_latino_pct"],
    }
    cc = st.column_config
    pct_bar = lambda label: cc.ProgressColumn(label, min_value=0, max_value=100, format="%.1f%%")  # noqa: E731
    config = {
        "rank": cc.NumberColumn("#", width="small"),
        "city": cc.TextColumn("Market", width="medium"),
        "county": cc.TextColumn("County"),
        "zip_code": cc.TextColumn("ZIP"),
        "BI_Score": cc.ProgressColumn("Opportunity score", min_value=0, max_value=100, format="%.0f"),
        "lq": cc.NumberColumn("Sector LQ", format="%.2f", help="Location quotient: >1 means more concentrated than the U.S."),
        "median_income": cc.NumberColumn("Median income", format="$%d"),
        "gdp_growth_pct": cc.NumberColumn("GDP growth", format="%.1f%%"),
        "edu_associate_pct": pct_bar("Associate"),
        "edu_bachelor_pct": pct_bar("Bachelor's"),
        "edu_graduate_pct": pct_bar("Graduate"),
        "highly_educated_pct": pct_bar("Bachelor's+"),
        "race_white_pct": pct_bar("White (non-Hisp.)"),
        "race_black_pct": pct_bar("Black (non-Hisp.)"),
        "race_asian_pct": pct_bar("Asian (non-Hisp.)"),
        "race_hispanic_latino_pct": pct_bar("Hispanic/Latino"),
    }
    cols = VIEWS[view_name]
    st.dataframe(mx[cols], column_config=config, hide_index=True, width="stretch", height=min(80 + 36 * len(mx), 640))
    st.caption(f"{len(mx)} markets · LQ and GDP are county-level, so ZIPs in the same county share a value. "
               "Hispanic/Latino is an ethnicity measured separately from race.")
    st.download_button("Download this view (CSV)", mx[cols].to_csv(index=False).encode(),
                       file_name="synoptic_bi_markets.csv", mime="text/csv", icon=":material/download:")


def page_compare() -> None:
    market_settings()
    page_header("Markets", "Compare markets", "Choose up to four markets to see them side by side.")
    if not market_warnings():
        return
    chosen = st.multiselect("Markets", list(view["city"]), default=list(view["city"][:3]), max_selections=4)
    if not chosen:
        st.info("Pick at least one market.")
        return
    cmp = view[view["city"].isin(chosen)].set_index("city").loc[chosen]
    table = pd.DataFrame({
        "Opportunity score": cmp["BI_Score"].map("{:.0f}".format),
        "Median income": cmp["median_income"].map("${:,.0f}".format),
        "GDP growth": cmp["gdp_growth_pct"].map(lambda v: "n/a" if pd.isna(v) else f"{v:.1f}%"),
        "Sector LQ": cmp["lq"].map(lambda v: "n/a" if pd.isna(v) else f"{v:.2f}"),
        "Bachelor's+": cmp["highly_educated_pct"].map("{:.1f}%".format),
        "Associate": cmp["edu_associate_pct"].map("{:.1f}%".format),
    }).T
    st.dataframe(table, width="stretch")
    long = pd.DataFrame([{"Market": c, "Component": n, "Points": cmp.loc[c, f"c_{n}"]} for c in chosen for n in parts])
    st.altair_chart(
        alt.Chart(long).mark_bar().encode(
            x=alt.X("Market:N", sort=chosen, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Points:Q", title="Score points"),
            color=alt.Color("Component:N", scale=alt.Scale(range=[NAVY, TEAL, "#5eb8c4", "#f59e0b"])),
            tooltip=["Market", "Component", alt.Tooltip("Points:Q", format=".1f")],
        ).properties(height=320),
        width="stretch",
    )


def page_batch() -> None:
    page_header("Markets", "Batch lookup", "Score a list of up to 60 sites or ZIP codes at once.")
    batch_ui.render()


def page_branches() -> None:
    page_header("Lenders", "Branches & small businesses",
                "Where small businesses are concentrated, and how many bank branches serve them.")
    banking_ui.render()
    ai_tools.attach_banking(ss.get("banking_ctx"))


def page_ask() -> None:
    page_header("Deliver", "Ask Synoptic",
                "Ask questions in plain English. Every figure comes from the app's own numbers, and race/ethnicity "
                "columns are never shared with the AI.")
    if not ai_enabled():
        st.info("Ask Synoptic is switched off. Add `ANTHROPIC_API_KEY` to your secrets to enable it "
                "(create a key in the Claude Console). See DEPLOY.md for where secrets go.")
        return
    client = get_client()
    if not ai_tools.banking:
        st.caption("Bank questions need the banking data: open **Branches & small businesses** once, then come back.")
    MAX_TURNS = 25
    chat = ss.setdefault("ai_chat", [])
    st.caption("Answers use the market settings currently chosen on the Markets pages.")
    examples = [
        "Which markets have bachelor's+ above 40% and income over $70k?",
        "Rank the top 5 markets for healthcare concentration.",
        f"Why is {top['city']} ranked first?" if top is not None else "Which markets score highest?",
        "Which ZIPs have many small businesses but few bank branches?",
        "Who are the main bank competitors in ZIP 33131?",
        "Which ZIPs look saturated with bank branches?",
    ]
    if not chat:
        for row_start in range(0, len(examples), 3):
            ex_cols = st.columns(3)
            for j, q in enumerate(examples[row_start:row_start + 3]):
                if ex_cols[j].button(q, key=f"ex{row_start + j}", width="stretch"):
                    ss["pending_q"] = q

    for m in chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("tools"):
                with st.expander("How this was answered"):
                    for t in m["tools"]:
                        st.code(f'{t["name"]}({json.dumps(t["input"])})', language="python")

    prompt = st.chat_input("Ask about markets, sectors, income, education, banks…", max_chars=500)
    prompt = prompt or ss.pop("pending_q", None)
    if prompt:
        if sum(1 for m in chat if m["role"] == "user") >= MAX_TURNS:
            st.warning("Chat limit reached for this session. Clear the chat to keep going.")
        else:
            chat.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Analyzing…"):
                    try:
                        out = run_chat(client, chat_model(), ai_tools,
                                       [{"role": m["role"], "content": m["content"]} for m in chat])
                    except Exception as exc:  # noqa: BLE001
                        out = None
                        chat.pop()  # drop the unanswered question so the history stays valid
                        st.error(f"The AI request failed ({type(exc).__name__}). Check ANTHROPIC_API_KEY and try again.")
                if out:
                    st.markdown(out["text"])
                    chat.append({"role": "assistant", "content": out["text"], "tools": out["tools"]})
                    if out["tools"]:
                        with st.expander("How this was answered"):
                            for t in out["tools"]:
                                st.code(f'{t["name"]}({json.dumps(t["input"])})', language="python")
    if chat and st.button("Clear chat", icon=":material/delete:"):
        ss["ai_chat"] = []
        st.rerun()


def page_memos() -> None:
    page_header("Deliver", "Memos & briefs",
                "Write an AI brief, then turn the current view into a branded Word and PDF memo.")
    step1, step2 = st.columns(2, gap="large")

    # ---- Step 1: AI brief
    with step1:
        with st.container(border=True):
            st.markdown('<div class="section-title">1. Written brief (optional)</div>'
                        '<div class="section-sub">An executive summary written from the dashboard figures.</div>',
                        unsafe_allow_html=True)
            if not ai_enabled():
                st.info("Add ANTHROPIC_API_KEY to write briefs. Without it, the memo uses the data tables alone.")
            elif view.empty:
                st.info("No markets match the current settings, so there is nothing to brief on.")
            else:
                c1, c2 = st.columns([2, 1])
                purpose = c1.selectbox("Brief for", PURPOSES)
                top_n = c2.slider("Markets to cover", 3, 8, 5)
                signature = json.dumps([purpose, top_n, selected_sector, filters_state, weights_pct, str(loaded_at)])
                if st.button("Write brief", type="primary", icon=":material/edit_note:"):
                    with st.spinner("Writing your brief…"):
                        try:
                            text = generate_brief(get_client(), brief_model(), ai_tools, purpose, top_n)
                            ss["brief"] = {"text": text, "sig": signature,
                                           "label": f"{purpose} · {selected_sector} · data as of {loaded_at}"}
                        except Exception as exc:  # noqa: BLE001
                            st.error(f"The AI request failed ({type(exc).__name__}). Check ANTHROPIC_API_KEY and try again.")
                saved = ss.get("brief")
                if saved and saved["sig"] != signature:
                    st.caption("Settings or data changed since this brief was written. Write it again to refresh it.")

    # ---- Step 2: memo files
    with step2:
        with st.container(border=True):
            st.markdown('<div class="section-title">2. Board-ready memo</div>'
                        '<div class="section-sub">Executive summary, macro scorecard, sector mix, bank-branch analysis '
                        'and a compliance note.</div>', unsafe_allow_html=True)
            saved_brief = ss.get("brief")
            prepared_for = st.text_input("Prepared for (optional)",
                                         placeholder="e.g. Investment Committee, Q4 expansion review", key="memo_for")
            if view.empty:
                st.info("No markets match the current settings. Adjust them on the Markets pages.")
                return
            if len(view) > 3:  # a slider needs min < max; with 3 or fewer markets, include them all
                n_mk = st.slider("Markets to include", 3, min(12, len(view)), min(8, len(view)), key="memo_n")
            else:
                n_mk = len(view)
                st.caption(f"Including all {n_mk} market(s) that match your settings.")
            if saved_brief:
                st.success(f"Executive summary will use your brief: {saved_brief['label']}")
            if "banking_ctx" not in ss:
                st.caption("The banking section is included once **Branches & small businesses** has been opened.")
            if st.button("Build memo files", type="primary", key="memo_build", icon=":material/description:"):
                with st.spinner("Building your memo…"):
                    try:
                        purpose_lbl = saved_brief["label"].split(" · ")[0] if saved_brief else "Market screening"
                        payload = memo_mod.collect(view, sector_lq, selected_sector, weights_pct, filters_state, loaded_at,
                                                   status, ss.get("banking_ctx"),
                                                   saved_brief["text"] if saved_brief else None,
                                                   purpose_lbl, prepared_for, top_n=n_mk)
                        ss["memo_files"] = {"docx": memo_mod.build_docx(payload), "pdf": memo_mod.build_pdf(payload),
                                            "built": datetime.now().strftime("%H:%M")}
                    except Exception as exc:  # noqa: BLE001
                        ss.pop("memo_files", None)
                        st.error(f"Could not build the memo ({type(exc).__name__}: {exc}). "
                                 "If this mentions a missing module, add python-docx and reportlab to requirements.txt.")
            mf = ss.get("memo_files")
            if mf:
                d1, d2 = st.columns(2)
                d1.download_button("Word (.docx)", mf["docx"], file_name="synoptic_bi_memo.docx",
                                   mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                   width="stretch", icon=":material/download:")
                d2.download_button("PDF", mf["pdf"], file_name="synoptic_bi_memo.pdf", mime="application/pdf",
                                   width="stretch", icon=":material/download:")
                st.caption(f"Built at {mf['built']} from the current settings. Build again after changing them.")

    saved = ss.get("brief")
    if saved:
        st.write("")
        with st.container(border=True):
            st.markdown(saved["text"])
        st.caption(f"AI-generated from dashboard figures: {saved['label']}. Verify before acting on it.")
        dl1, dl2 = st.columns(2)
        dl1.download_button("Download brief (Word .docx)",
                            memo_mod.build_brief_docx(saved["text"], saved["label"],
                                                      [f"{r.Source}: {r.State}" for r in
                                                       status[["Source", "State"]].itertuples()], loaded_at),
                            file_name="synoptic_bi_brief.docx",
                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            width="stretch", icon=":material/download:")
        dl2.download_button("Download brief (Markdown)", saved["text"].encode(), file_name="synoptic_bi_brief.md",
                            mime="text/markdown", width="stretch", icon=":material/download:")


def page_how() -> None:
    page_header("Help & settings", "How it works")
    st.info("Synoptic BI combines public economic and demographic indicators into one transparent score to "
            "support early-stage market screening. It supports, and does not replace, on-the-ground due diligence.")
    b1, b2 = st.columns(2, gap="large")
    with b1:
        st.markdown("#### Business applications")
        st.markdown(
            "- **Site selection:** screen markets on growth, income, education and sector concentration.\n"
            "- **Recruiting & staffing:** compare associate, bachelor's and graduate attainment.\n"
            "- **B2B sales prospecting:** use the income and education filters to prioritize higher-spending markets.\n"
            "- **Market context:** demographic columns are informational only. They are not a compliance tool and "
            "must not be used to include or exclude communities from services, lending or housing. Consult counsel on "
            "fair-lending, fair-housing and civil rights obligations."
        )
    with b2:
        st.markdown("#### Quick guide")
        st.markdown(
            "1. Open **Market finder** and set the sector, minimums and weights in the sidebar.\n"
            "2. Use **Market table** to search and download, and **Compare markets** for side-by-side views.\n"
            "3. Use **Branches & small businesses** and **Bank profiles** for lender analysis.\n"
            "4. Use **Ask Synoptic** for plain-English questions (requires an Anthropic API key).\n"
            "5. Use **Memos & briefs** to produce a Word or PDF memo for a client."
        )
    st.markdown("#### Score methodology")
    st.write("Opportunity score = weighted average of four min-max normalized components (0-1) scaled to 0-100: sector "
             "location quotient, GDP growth, median income and bachelor's-plus attainment. Defaults are 30/20/30/20. "
             "Scores are relative to all markets in the dataset (before filtering). Missing values are replaced by the "
             "median for scoring only.")


def page_sources() -> None:
    page_header("Help & settings", "Data sources",
                f"Last refreshed {loaded_at}. Cached for 6 hours; use Refresh live data on a Markets page.")
    rows = [status]
    bank = ss.get("_banking_sources")
    if isinstance(bank, pd.DataFrame) and not bank.empty:
        rows.append(bank)
    else:
        rows.append(pd.DataFrame([
            {"Source": s_, "Feeds": f_, "State": "Not loaded", "Detail": "Loads when Branches & small businesses opens"}
            for s_, f_ in (("Census CBP", "Small businesses by ZIP and size"),
                           ("FDIC Summary of Deposits", "Bank branches and deposits"),
                           ("Census ACS (population)", "Residents per ZIP"))]))
    try:
        from routing import ors_key
        has_ors = bool(ors_key())
    except Exception:  # noqa: BLE001
        has_ors = False
    rows.append(pd.DataFrame([
        {"Source": "OpenRouteService", "Feeds": "Drive-time areas (Branches page)",
         "State": "Key set" if has_ors else "Not set up",
         "Detail": "Used when Drive time is selected" if has_ors else "Straight-line radius is used instead"},
        {"Source": "Anthropic Claude", "Feeds": "Ask Synoptic, briefs and memos",
         "State": "Enabled" if ai_enabled() else "Not set up",
         "Detail": "AI features available" if ai_enabled() else "AI features are hidden"},
    ]))
    all_sources = pd.concat(rows, ignore_index=True)
    all_sources = all_sources[[c for c in ("Source", "Feeds", "State", "Detail") if c in all_sources.columns]]
    st.dataframe(all_sources, hide_index=True, width="stretch",
                 column_config={"State": st.column_config.TextColumn("State", width="small")})
    if offline():
        st.info("Offline mode is on (SYNOPTIC_OFFLINE). Live fetching is disabled.")
    st.divider()
    st.markdown('<div class="section-title">Connection check</div>'
                '<div class="section-sub">Tests every source once from this server and says exactly what is wrong. '
                'Key values are never shown.</div>', unsafe_allow_html=True)
    if st.button("Run connection check", icon=":material/network_check:"):
        with st.spinner("Testing each source…"):
            ss["diag"] = run_diagnostics()
    if "diag" in ss:
        st.dataframe(ss["diag"], hide_index=True, width="stretch")


# ================================================================== NAVIGATION
MISSING_PAGES: list[str] = []


def _find_page_file(name: str):
    """Find a page file even if the folder or file name is slightly off: pages/, Pages/, page/ or the main
    folder, any capitalisation, and download copies such as "Macro_Outlook (1).py" or "Macro_Outlook-2.py"."""
    import re as _re
    stem = os.path.splitext(name)[0].lower()
    pat = _re.compile(rf"^{_re.escape(stem)}(\s*\(\d+\)|-\d+)?\.py$", _re.I)
    exact = os.path.join(HERE, "pages", name)
    if os.path.exists(exact):
        return exact
    for root, dirs, files in os.walk(HERE):
        dirs[:] = [d for d in dirs if not d.startswith((".", "__")) and d not in ("venv", "node_modules")]
        if os.path.relpath(root, HERE).count(os.sep) > 1:
            continue
        for fn in sorted(files):
            if pat.match(fn) and os.path.join(root, fn) != os.path.abspath(__file__):
                return os.path.join(root, fn)
    return None


def _file_page(name: str, title: str, icon: str, url_path: str):
    """A page from pages/, added only when its file is in the repo (see MISSING_PAGES)."""
    path = _find_page_file(name)
    if path is None:
        MISSING_PAGES.append(f"{title} (pages/{name})")
        return None
    return st.Page(path, title=title, icon=icon, url_path=url_path)


P = {
    "home": st.Page(page_home, title="Home", icon=":material/home:", url_path="home", default=True),
    "finder": st.Page(page_finder, title="Market finder", icon=":material/travel_explore:", url_path="market-finder"),
    "table": st.Page(page_table, title="Market table", icon=":material/table_view:", url_path="market-table"),
    "compare": st.Page(page_compare, title="Compare markets", icon=":material/compare_arrows:", url_path="compare"),
    "opportunity": _file_page("Opportunity_Engine.py", "Opportunity engine", ":material/explore:", "opportunity-engine"),
    "batch": st.Page(page_batch, title="Batch lookup", icon=":material/upload_file:", url_path="batch"),
    "branches": st.Page(page_branches, title="Branches & small businesses", icon=":material/account_balance:",
                        url_path="branches"),
    "profiles": _file_page("Bank_Financials.py", "Bank profiles", ":material/monitoring:", "bank-profiles"),
    "macro": _file_page("Macro_Outlook.py", "Macro outlook", ":material/trending_up:", "macro-outlook"),
    "fed": _file_page("Fed_Impact.py", "Fed decision impact", ":material/account_balance_wallet:", "fed-impact"),
    "ask": st.Page(page_ask, title="Ask Synoptic", icon=":material/forum:", url_path="ask"),
    "memos": st.Page(page_memos, title="Memos & briefs", icon=":material/description:", url_path="memos"),
    "how": st.Page(page_how, title="How it works", icon=":material/help:", url_path="how-it-works"),
    "sources": st.Page(page_sources, title="Data sources", icon=":material/database:", url_path="data-sources"),
}
P = {k: v for k, v in P.items() if v is not None}

SECTIONS = {
    "": ["home"],
    "Markets": ["finder", "table", "compare", "opportunity", "batch"],
    "Lenders": ["branches", "profiles"],
    "Macro": ["macro", "fed"],
    "Deliver": ["ask", "memos"],
    "Help & settings": ["how", "sources"],
}
nav = {sec: [P[k] for k in keys if k in P] for sec, keys in SECTIONS.items()}
nav = {sec: pages for sec, pages in nav.items() if pages}

st.navigation(nav, position="sidebar", expanded=True).run()

st.markdown('<div class="site-footer"><b>Synoptic BI</b> by ERJ Consulting · '
            '<a href="https://ericrolexjoseph.com" target="_blank">ericrolexjoseph.com</a><br>Data: U.S. Census Bureau (ACS, County Business Patterns), '
            'Bureau of Labor Statistics (QCEW), Bureau of Economic Analysis, FDIC, Federal Reserve (FRED). '
            'For informational purposes only; not legal or investment advice.</div>', unsafe_allow_html=True)
