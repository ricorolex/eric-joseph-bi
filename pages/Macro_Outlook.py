"""Synoptic BI: Macro outlook.

Forecasts of the next US releases (refit automatically after each one), plus Florida, Latin America &
Caribbean, rates & credit context and the model's track record. Replaces the old Macro Quant page:
no prediction markets, no trade sizing. Not investment advice.
"""
from datetime import timedelta
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

import macro_core as mc

try:
    st.set_page_config(page_title="Macro outlook · Synoptic BI", layout="wide")
except Exception:  # noqa: BLE001
    pass

NAVY, TEAL, AMBER = "#0b1f3a", "#0e7490", "#b45309"

mc.header("Macro", "Macro outlook: what comes next?",
          "Forecasts for the US, Florida and Latin America, refreshed after every release. "
          f"As of {mc.NOW:%b %d, %Y %H:%M} ET.")

if not mc.FRED_KEY:
    st.warning("FRED_API_KEY is not set, so forecasts use hand-entered values and the Florida and rates tabs are "
               "empty. Add the key in Render > Environment (the same one the Opportunity Engine uses).")

with st.sidebar:
    st.markdown("### Macro settings")
    model_weight = st.slider("Weight on model vs consensus", 0.0, 1.0, 0.5, 0.1, key="mo_weight",
                             help="Used only when a consensus is entered for the upcoming period (CONSENSUS in macro_core.py).")
    if st.button("Refresh macro data", key="mo_refresh"):
        st.cache_data.clear()
        st.rerun()

with st.spinner("Updating forecasts…"):
    S = {d["key"]: mc.build_state(d, model_weight) for d in mc.INDICATORS}
    FED = mc.fed_state(mc.fed_token())

tab_us, tab_fl, tab_lac, tab_rates, tab_track = st.tabs(
    ["United States", "Florida", "Latin America & Caribbean", "Rates & credit", "Track record"])


def f(key, v):
    return mc.BY_KEY[key]["fmt"] % v


def rng(key):
    s = S[key]
    return f"{f(key, s['mu'] - s['sigma'])} to {f(key, s['mu'] + s['sigma'])}"


def when(s):
    return s["release"].strftime("%b %d") if s.get("release") else "–"


# ================================================================== UNITED STATES
with tab_us:
    c1, c2, c3, c4 = st.columns(4)
    s = S["CPI"]
    c1.markdown(mc.card(f"Inflation, {s['period']} (monthly)", f("CPI", s["mu"]), f"Likely range {rng('CPI')}",
                        f"Last {s['reading']} · out {when(s)}"), unsafe_allow_html=True)
    s = S["PAYROLLS"]
    c2.markdown(mc.card(f"Jobs added, {s['period']}", f("PAYROLLS", s["mu"]), f"Likely range {rng('PAYROLLS')}",
                        f"Last {s['reading']} · out {when(s)}"), unsafe_allow_html=True)
    if FED["upper"] is not None:
        rate_now = f"{FED['lower']:.2f}–{FED['upper']:.2f}%"
    else:
        rate_now = "n/a"
    exp = mc.FOMC_EXPECTED_BPS
    exp_txt = "hold" if exp == 0 else (f"cut {abs(exp)/100:.2f} pt" if exp < 0 else f"raise {exp/100:.2f} pt")
    nm = FED["next_meeting"]
    c3.markdown(mc.card("Fed policy rate", rate_now,
                        f"Expected at next meeting: {exp_txt}"
                        + (f" ({mc.FOMC_CUT_CHANCE:.0%} chance)" if mc.FOMC_CUT_CHANCE else ""),
                        f"Next meeting {nm:%b %d}" if nm else ""), unsafe_allow_html=True)
    s = S["GDP"]
    gdpnow = mc.safe_series("GDPNOW", "2024-01-01")
    bench = f"Atlanta Fed GDPNow {gdpnow.iloc[-1]:.1f}%" if gdpnow is not None else ""
    c4.markdown(mc.card(f"GDP growth, {s['period']}", f("GDP", s["mu"]), f"Likely range {rng('GDP')}",
                        " · ".join(x for x in [f"Last {s['reading']}", bench] if x)), unsafe_allow_html=True)
    st.caption("Likely range = the model's typical miss on recent releases (about 2 times in 3 the actual lands inside). "
               "The Fed's expected move is set by hand before each meeting.")

    left, right = st.columns([1.7, 1], gap="large")
    with left:
        labels = [d["name"] for d in mc.INDICATORS]
        pick = st.selectbox("Indicator", labels, index=0, key="mo_pick")
        d = mc.INDICATORS[labels.index(pick)]
        s = S[d["key"]]
        hist = s["history"]
        if len(hist):
            n = {"M": 24, "W": 52, "Q": 12}[d["freq"]]
            h = hist.tail(n).rename("value").reset_index().rename(columns={"index": "date"})
            h["kind"] = "Actual"
            nxt = mc.next_period(hist.index[-1], d["freq"])
            fc = pd.DataFrame({"date": [hist.index[-1], nxt], "value": [hist.iloc[-1], s["mu"]], "kind": "Forecast"})
            band = pd.DataFrame({"date": [nxt], "lo": [s["mu"] - s["sigma"]], "hi": [s["mu"] + s["sigma"]],
                                 "lo2": [s["mu"] - 2 * s["sigma"]], "hi2": [s["mu"] + 2 * s["sigma"]]})
            base = alt.Chart(h).mark_line(color=NAVY, strokeWidth=2.5, point=alt.OverlayMarkDef(size=18)).encode(
                x=alt.X("date:T", title=None), y=alt.Y("value:Q", title=d["unit"], scale=alt.Scale(zero=False)),
                tooltip=[alt.Tooltip("date:T"), alt.Tooltip("value:Q", format=".2f")])
            fline = alt.Chart(fc).mark_line(color=TEAL, strokeDash=[6, 4], strokeWidth=2.5).encode(x="date:T", y="value:Q")
            fpt = alt.Chart(fc.tail(1)).mark_point(color=TEAL, filled=True, size=110).encode(
                x="date:T", y="value:Q", tooltip=[alt.Tooltip("value:Q", title="Forecast", format=".2f")])
            r2 = alt.Chart(band).mark_rule(color=TEAL, opacity=0.25, strokeWidth=14).encode(x="date:T", y="lo2:Q", y2="hi2:Q")
            r1 = alt.Chart(band).mark_rule(color=TEAL, opacity=0.55, strokeWidth=14).encode(x="date:T", y="lo:Q", y2="hi:Q")
            mc.wide(st.altair_chart, (base + r2 + r1 + fline + fpt).properties(height=300))
            st.caption(f"Navy: actual releases. Teal: forecast for {s['period']}, with the likely range (darker) and a "
                       "wider range that covers about 19 times in 20 (lighter).")
        else:
            st.info("History appears here once FRED_API_KEY is set.")

        # plain-English summary built from the forecasts
        bits = []
        for key, up, down in (("CPI", "inflation is expected to run a little hotter than last month",
                                "inflation is expected to cool slightly from last month"),
                              ("PAYROLLS", "hiring is expected to pick up", "hiring is expected to slow"),
                              ("UNRATE", "unemployment is expected to edge up", "unemployment is expected to edge down")):
            st_ = S[key]
            if st_.get("last") is not None:
                gap = st_["mu"] - st_["last"]
                if abs(gap) >= mc.BY_KEY[key]["tick"] / 2:
                    bits.append(up if gap > 0 else down)
        fed_txt = {True: "the Fed is expected to cut at its next meeting", False: "the Fed is expected to hold"}[exp < 0] \
            if exp <= 0 else "the Fed is expected to raise rates"
        bits.append(fed_txt)
        if gdpnow is not None and S["GDP"].get("mu") is not None:
            diff = S["GDP"]["mu"] - float(gdpnow.iloc[-1])
            bits.append("our GDP forecast is close to the Atlanta Fed's" if abs(diff) < 0.75 else
                        f"our GDP forecast is {'above' if diff > 0 else 'below'} the Atlanta Fed's, so watch for a surprise")
        mc.plain(escape("; ".join(bits) + "."))

    with right:
        st.markdown('<div class="section-title">Coming up</div>', unsafe_allow_html=True)
        cal = []
        for d in mc.INDICATORS:
            s = S[d["key"]]
            if s.get("release") and s["release"] - mc.NOW < timedelta(days=45):
                cal.append((s["release"], d["short"], f(d["key"], s["mu"])))
        if nm:
            cal.append((nm, "Fed rate decision", exp_txt))
        cal.sort(key=lambda x: x[0])
        if cal:
            mc.wide(st.dataframe, pd.DataFrame([{"Date (ET)": t.strftime("%a %b %d, %H:%M"), "Release": n,
                                                 "Forecast": v} for t, n, v in cal[:10]]),
                    hide_index=True, height=min(60 + 36 * min(len(cal), 10), 420))
        st.markdown('<div class="section-title">What it means for clients</div>', unsafe_allow_html=True)
        cut = exp < 0
        st.markdown(
            f"- **Banks and credit unions:** {'a cut lowers deposit costs but squeezes loan yields.' if cut else 'steady rates keep margins stable; watch deposit competition.'}\n"
            f"- **Real estate buyers:** {'mortgage rates may ease slightly.' if cut else 'mortgage rates are unlikely to fall much.'}\n"
            f"- **Latin American businesses:** {'a softer dollar helps importers paying in local currency.' if cut else 'a firm dollar keeps imports from the US expensive.'}\n\n"
            "See **Fed decision impact** for the full picture.")

    st.markdown('<div class="section-title">All forecasts</div>', unsafe_allow_html=True)
    rows = []
    for d in mc.INDICATORS:
        s = S[d["key"]]
        rows.append({"Indicator": d["name"], "Latest": s["reading"], "Forecast for": s["period"],
                     "Forecast": f(d["key"], s["mu"]), "Likely range": rng(d["key"]),
                     "Consensus": f(d["key"], s["consensus"]) if s["consensus"] is not None else "–",
                     "Next release (ET)": s["release"].strftime("%a %b %d, %H:%M") if s.get("release") else "–",
                     "Status": s["status"], "Data": "Auto (FRED)" if s["auto"] else "Manual"})
    mc.wide(st.dataframe, pd.DataFrame(rows), hide_index=True)
    notes = [f"{mc.BY_KEY[k]['short']}: {S[k]['note']}" for k in S if S[k]["note"]]
    if notes:
        with st.expander("Notes"):
            for n in notes:
                st.write("• " + n)


# ================================================================== FLORIDA
def _line(series, title, unit, color=TEAL, height=220):
    df = series.rename("v").reset_index().rename(columns={"index": "date"})
    return alt.Chart(df).mark_line(color=color, strokeWidth=2.5).encode(
        x=alt.X("date:T", title=None), y=alt.Y("v:Q", title=unit, scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("date:T"), alt.Tooltip("v:Q", format=",.1f")]).properties(height=height, title=title)


with tab_fl:
    fl_ur, us_ur = mc.safe_series("FLUR"), mc.safe_series("UNRATE")
    fl_jobs = mc.safe_series("FLNA")
    mia_cpi, us_cpi = mc.safe_series("CUURA320SA0"), mc.safe_series("CPIAUCSL")
    fl_hpi = mc.safe_series("FLSTHPI", "2010-01-01")
    fl_act = mc.safe_series("FLPHCI")
    fl_permits = mc.safe_series("FLBPPRIVSA")
    if fl_ur is None and fl_jobs is None:
        st.info("Florida data needs FRED_API_KEY.")
    else:
        fl_fc = None
        if fl_ur is not None and len(fl_ur) > 30:
            mu, sig, _ = mc.fit_and_backtest(fl_ur, "M")
            fl_fc = (mu, sig)
        mia_yoy, us_yoy, hpi_yoy = mc.yoy(mia_cpi), mc.yoy(us_cpi), mc.yoy(fl_hpi)
        jobs_12 = mc.change_over(fl_jobs, 1)
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(mc.card("Florida unemployment", mc.fmt_pct(mc.latest(fl_ur)[0]),
                            f"Forecast next month {fl_fc[0]:.1f}%" if fl_fc else "",
                            f"US {mc.fmt_pct(mc.latest(us_ur)[0])}"), unsafe_allow_html=True)
        c2.markdown(mc.card("Jobs added, last 12 months", mc.fmt_num(jobs_12, 0, "+" if (jobs_12 or 0) >= 0 else "", "K"),
                            "Florida nonfarm payrolls",
                            f"as of {mc.latest(fl_jobs)[1]:%b %Y}" if fl_jobs is not None else ""), unsafe_allow_html=True)
        c3.markdown(mc.card("Miami-area inflation, 1 yr", mc.fmt_pct(None if mia_yoy is None else float(mia_yoy.iloc[-1])),
                            f"US {mc.fmt_pct(None if us_yoy is None else float(us_yoy.iloc[-1]))}",
                            f"as of {mia_yoy.index[-1]:%b %Y}" if mia_yoy is not None else ""), unsafe_allow_html=True)
        c4.markdown(mc.card("Florida home prices, 1 yr", mc.fmt_pct(None if hpi_yoy is None else float(hpi_yoy.iloc[-1]), sign=True),
                            "FHFA house price index",
                            f"as of Q{(hpi_yoy.index[-1].month - 1)//3 + 1} {hpi_yoy.index[-1].year}" if hpi_yoy is not None else ""),
                    unsafe_allow_html=True)
        st.write("")

        l, r = st.columns([1.5, 1], gap="large")
        with l:
            if fl_act is not None and len(fl_act) > 4:
                ch3 = ((fl_act / fl_act.shift(3) - 1) * 100).dropna().tail(18).rename("v").reset_index().rename(columns={"index": "date"})
                mc.wide(st.altair_chart, alt.Chart(ch3).mark_bar(color=TEAL, cornerRadiusEnd=3).encode(
                    x=alt.X("date:T", title=None), y=alt.Y("v:Q", title="% change over 3 months"),
                    color=alt.condition("datum.v < 0", alt.value(AMBER), alt.value(TEAL)),
                    tooltip=[alt.Tooltip("date:T"), alt.Tooltip("v:Q", format=".2f")]
                ).properties(height=220, title="Florida economic activity (Philadelphia Fed index)"))
            if fl_permits is not None:
                mc.wide(st.altair_chart, _line(fl_permits.tail(60), "New housing units permitted, Florida (monthly, SA)",
                                               "units"))
        with r:
            st.markdown('<div class="section-title">Metro areas: unemployment</div>', unsafe_allow_html=True)
            metros = {"Miami–Fort Lauderdale": "MIAM112URN", "Tampa–St. Petersburg": "TAMP312URN",
                      "Orlando": "ORLA712URN", "Jacksonville": "JACK212URN"}
            mrows = []
            for name, sid in metros.items():
                s_ = mc.safe_series(sid)
                v, t = mc.latest(s_)
                ch = mc.change_over(s_, 1)
                mrows.append({"Metro": name, "Rate": mc.fmt_pct(v), "vs 1 yr ago": "n/a" if ch is None else f"{ch:+.1f} pt",
                              "As of": t.strftime("%b %Y") if t is not None else "–"})
            mc.wide(st.dataframe, pd.DataFrame(mrows), hide_index=True)
            st.caption("Metro rates are not seasonally adjusted, so compare with a year ago, not last month.")
            bits = []
            if fl_ur is not None and us_ur is not None:
                gap = float(fl_ur.iloc[-1] - us_ur.iloc[-1])
                bits.append(f"Florida's unemployment is {abs(gap):.1f} pt {'below' if gap < 0 else 'above'} the US rate")
            if mia_yoy is not None and us_yoy is not None:
                g = float(mia_yoy.iloc[-1] - us_yoy.iloc[-1])
                bits.append(f"prices in the Miami area are rising {'faster' if g > 0 else 'slower'} than nationally "
                            f"({mia_yoy.iloc[-1]:.1f}% vs {us_yoy.iloc[-1]:.1f}%)")
            if hpi_yoy is not None:
                bits.append(f"Florida home prices are {'up' if hpi_yoy.iloc[-1] >= 0 else 'down'} "
                            f"{abs(hpi_yoy.iloc[-1]):.1f}% over a year")
            if bits:
                mc.plain(escape("; ".join(bits) + "."))
        st.caption("Sources: BLS (state and metro jobs, Miami-area CPI), FHFA, Census building permits, Philadelphia Fed, "
                   "all via FRED. Miami-area CPI is published every other month.")


# ================================================================== LATIN AMERICA & CARIBBEAN
with tab_lac:
    yr = mc.NOW.year + 1
    try:
        gdp_imf, cpi_imf = mc.imf_indicator("NGDP_RPCH"), mc.imf_indicator("PCPIPCH")
        imf_ok = True
    except Exception as exc:  # noqa: BLE001
        gdp_imf, cpi_imf, imf_ok = {}, {}, False
        st.warning(f"IMF forecasts unavailable right now ({type(exc).__name__}).")
    try:
        remit = mc.worldbank_remittances()
    except Exception:  # noqa: BLE001
        remit = {}
    brent, coffee, sugar = mc.safe_series("DCOILBRENTEU"), mc.safe_series("PCOFFOTMUSDM"), mc.safe_series("PSUGAISAUSDM")
    mxn, brl = mc.safe_series("DEXMXUS"), mc.safe_series("DEXBZUS")

    def fx_change(s):  # local currency per dollar -> currency's change vs the dollar over a year
        if s is None or len(s) < 260:
            return None
        then = s[s.index <= s.index[-1] - pd.DateOffset(years=1)]
        return None if not len(then) else (float(then.iloc[-1]) / float(s.iloc[-1]) - 1) * 100

    c1, c2, c3, c4 = st.columns(4)
    for col, name, s_, unit, fmt in ((c1, "Oil (Brent)", brent, "$ a barrel", "${:,.0f}"),
                                     (c2, "Coffee (arabica)", coffee, "cents a pound", "{:,.0f}¢"),
                                     (c3, "Sugar", sugar, "cents a pound", "{:,.1f}¢")):
        v, t = mc.latest(s_)
        y = mc.yoy(s_)
        col.markdown(mc.card(name, "n/a" if v is None else fmt.format(v),
                             "n/a" if y is None else f"{y.iloc[-1]:+.0f}% over 1 yr", f"{unit}, {t:%b %Y}" if t is not None else ""),
                     unsafe_allow_html=True)
    mx_ch = fx_change(mxn)
    c4.markdown(mc.card("Mexican peso vs dollar, 1 yr", mc.fmt_pct(mx_ch, sign=True),
                        f"Brazilian real {mc.fmt_pct(fx_change(brl), sign=True)}", "+ = currency stronger"),
                unsafe_allow_html=True)
    st.write("")

    rows = []
    for iso, name in mc.LAC.items():
        g = (gdp_imf.get(iso) or {}).get(str(yr))
        p = (cpi_imf.get(iso) or {}).get(str(yr))
        rm = remit.get(iso)
        rows.append({"Country": name, f"Growth {yr} (IMF)": mc.fmt_pct(g), f"Inflation {yr} (IMF)": mc.fmt_pct(p),
                     "Remittances": f"${rm[-1][1]/1e9:,.1f}B ({rm[-1][0]})" if rm else "n/a",
                     "Change": f"{(rm[-1][1]/rm[-2][1]-1)*100:+.0f}%" if rm and len(rm) == 2 and rm[-2][1] else "n/a"})
    l, r = st.columns([1.6, 1], gap="large")
    with l:
        st.markdown('<div class="section-title">Country outlook</div>', unsafe_allow_html=True)
        mc.wide(st.dataframe, pd.DataFrame(rows), hide_index=True)
        st.caption("Growth and inflation: IMF World Economic Outlook forecasts. Remittances: World Bank, latest year "
                   "available. Exchange rates and commodity prices: Federal Reserve and IMF via FRED.")
    with r:
        if imf_ok:
            ranked = sorted(((v.get(str(yr)), mc.LAC[k]) for k, v in gdp_imf.items() if v.get(str(yr)) is not None),
                            reverse=True)
            if ranked:
                txt = (f"{ranked[0][1]} and {ranked[1][1]} are forecast to grow fastest in {yr} "
                       f"({ranked[0][0]:.1f}% and {ranked[1][0]:.1f}%)" if len(ranked) > 1 else "")
                if mx_ch is not None:
                    txt += (f"; the peso is {'stronger' if mx_ch > 0 else 'weaker'} against the dollar than a year ago, "
                            f"which {'helps Mexican buyers of US goods' if mx_ch > 0 else 'makes US goods dearer for Mexican buyers'}")
                y_c = mc.yoy(coffee)
                if y_c is not None:
                    txt += (f"; coffee prices are {'down' if y_c.iloc[-1] < 0 else 'up'} {abs(y_c.iloc[-1]):.0f}% over a year, "
                            f"{'hurting' if y_c.iloc[-1] < 0 else 'helping'} growers in Colombia and Central America")
                mc.plain(escape(txt + "."))
        if mxn is not None:
            mc.wide(st.altair_chart, _line(mxn.tail(500), "Mexican pesos per US dollar", "MXN per $", NAVY, 200))
    st.caption("Next additions: Florida exports by country (Census trade data) and monthly remittances to Mexico (Banxico).")


# ================================================================== RATES & CREDIT
with tab_rates:
    mort, t10, t2, curve = (mc.safe_series(x) for x in ("MORTGAGE30US", "DGS10", "DGS2", "T10Y2Y"))
    sloos = mc.safe_series("DRTSCILM", "2010-01-01")
    if mort is None and t10 is None:
        st.info("Rates and credit data need FRED_API_KEY.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(mc.card("30-year mortgage rate", mc.fmt_pct(mc.latest(mort)[0], 2),
                            f"{mc.change_over(mort, 1):+.2f} pt over 1 yr" if mc.change_over(mort, 1) is not None else "",
                            "Freddie Mac weekly survey"), unsafe_allow_html=True)
        c2.markdown(mc.card("10-year Treasury", mc.fmt_pct(mc.latest(t10)[0], 2),
                            f"2-year {mc.fmt_pct(mc.latest(t2)[0], 2)}"), unsafe_allow_html=True)
        cv = mc.latest(curve)[0]
        c3.markdown(mc.card("Yield curve (10y − 2y)", "n/a" if cv is None else f"{cv:+.2f} pt",
                            "positive = normal" if (cv or 0) >= 0 else "negative = inverted"), unsafe_allow_html=True)
        sv, st_ = mc.latest(sloos)
        c4.markdown(mc.card("Banks tightening business loans", mc.fmt_pct(sv, 1),
                            "net share of banks, Fed survey",
                            f"Q{(st_.month - 1)//3 + 1} {st_.year}" if st_ is not None else ""), unsafe_allow_html=True)
        st.write("")

        l, r = st.columns([1.5, 1], gap="large")
        with l:
            growth = []
            for name, sid in (("Deposits", "DPSACBW027SBOG"), ("All loans", "TOTLL"), ("Business loans (C&I)", "BUSLOANS"),
                              ("Real estate loans", "REALLN"), ("Credit cards", "CCLACBW027SBOG"), ("Auto loans", "CARACBW027SBOG")):
                y = mc.yoy(mc.safe_series(sid, "2020-01-01"))
                if y is not None and len(y):
                    growth.append({"Type": name, "Growth": float(y.iloc[-1])})
            if growth:
                gdf = pd.DataFrame(growth)
                mc.wide(st.altair_chart, alt.Chart(gdf).mark_bar(cornerRadiusEnd=4, height=18).encode(
                    x=alt.X("Growth:Q", title="% change over 12 months"), y=alt.Y("Type:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
                    color=alt.condition("datum.Growth < 0", alt.value(AMBER), alt.value(TEAL)),
                    tooltip=["Type", alt.Tooltip("Growth:Q", format="+.1f")]
                ).properties(height=40 * len(gdf) + 20, title="US bank loans and deposits (Fed weekly H.8)"))
            if mort is not None:
                mc.wide(st.altair_chart, _line(mort.tail(160), "30-year mortgage rate", "%", NAVY, 200))
        with r:
            st.markdown('<div class="section-title">Delinquency rates (30+ days)</div>', unsafe_allow_html=True)
            drows = []
            for name, sid in (("Credit cards", "DRCCLACBS"), ("Commercial real estate", "DRCRELEXFACBS"),
                              ("Home mortgages", "DRSFRMACBS"), ("Business loans", "DRBLACBS")):
                s_ = mc.safe_series(sid, "2018-01-01")
                v, t = mc.latest(s_)
                ago = None if s_ is None else (s_[s_.index <= s_.index[-1] - pd.DateOffset(years=1)])
                drows.append({"Loan type": name, "Now": mc.fmt_pct(v, 2),
                              "1 yr ago": mc.fmt_pct(float(ago.iloc[-1]), 2) if ago is not None and len(ago) else "n/a",
                              "As of": f"Q{(t.month - 1)//3 + 1} {t.year}" if t is not None else "–"})
            mc.wide(st.dataframe, pd.DataFrame(drows), hide_index=True)
            bits = []
            ch = mc.change_over(mort, 1)
            if ch is not None:
                bits.append(f"mortgage rates are {abs(ch):.2f} pt {'lower' if ch < 0 else 'higher'} than a year ago")
            if sv is not None:
                bits.append("most banks have stopped tightening business-loan standards" if sv <= 5 else
                            "banks are still tightening business-loan standards")
            if bits:
                mc.plain(escape("; ".join(bits) + "."))
        st.caption("Sources: Freddie Mac, US Treasury, Federal Reserve (H.8, Senior Loan Officer Survey, charge-off and "
                   "delinquency rates), via FRED.")


# ================================================================== TRACK RECORD
with tab_track:
    score = []
    for d in mc.INDICATORS:
        bt = S[d["key"]]["backtest"]
        if not len(bt):
            continue
        mae = (bt["actual"] - bt["forecast"]).abs().mean()
        naive = (bt["actual"] - bt["naive"]).abs().mean()
        beat = ((bt["actual"] - bt["forecast"]).abs() < (bt["actual"] - bt["naive"]).abs()).mean()
        score.append({"Indicator": d["name"], "Releases tested": len(bt), "Average miss": round(mae, 3),
                      "Naive average miss": round(naive, 3), "Beat naive": f"{beat*100:.0f}%",
                      "Inside likely range": f"{bt['inside_range'].mean()*100:.0f}%",
                      "Bias": round((bt["actual"] - bt["forecast"]).mean(), 3)})
    if score:
        sdf = pd.DataFrame(score)
        total = int(sdf["Releases tested"].sum())
        beat_all = sum(((S[d['key']]['backtest']['actual'] - S[d['key']]['backtest']['forecast']).abs()
                        < (S[d['key']]['backtest']['actual'] - S[d['key']]['backtest']['naive']).abs()).sum()
                       for d in mc.INDICATORS if len(S[d['key']]['backtest']))
        inside_all = sum(S[d["key"]]["backtest"]["inside_range"].sum() for d in mc.INDICATORS if len(S[d["key"]]["backtest"]))
        c1, c2, c3 = st.columns(3)
        c1.markdown(mc.card("Releases tested", f"{total:,}", "each forecast uses only data available before it"),
                    unsafe_allow_html=True)
        c2.markdown(mc.card("Beat a naive guess", f"{beat_all/total*100:.0f}%", "naive = same as last release"),
                    unsafe_allow_html=True)
        c3.markdown(mc.card("Inside the likely range", f"{inside_all/total*100:.0f}%", "about 68% means honest ranges"),
                    unsafe_allow_html=True)
        mc.wide(st.dataframe, sdf, hide_index=True)
        mc.plain(escape(f"the model beat a simple 'same as last time' guess on {beat_all/total*100:.0f}% of "
                        f"{total:,} past releases, and actual results landed inside its likely range "
                        f"{inside_all/total*100:.0f}% of the time."))
        st.caption("Out-of-sample back-test over the last 24 months (52 weeks, 12 quarters). FRED serves revised data, "
                   "so early prints may differ slightly from what was first published.")
    else:
        st.info("The track record needs FRED_API_KEY.")

    with st.expander("Method"):
        st.markdown(f"""
**Self-updating.** History and release calendars come from FRED. When a release time passes, the page pulls the
data again, adds the new number, refits and forecasts the next release. Until FRED posts it, the indicator shows
*Awaiting data*.

**Forecast.** A simple time-series model (AR(1) with intercept) on the last 10 years (monthly), 5 years (weekly) or
15 years (quarterly), leaving March 2020 to December 2021 out. If a consensus is entered for the upcoming period,
forecast = {model_weight:.1f} × model + {1 - model_weight:.1f} × consensus.

**Likely range.** The model's own typical miss (root-mean-square error) on recent releases, so it widens after
misses and narrows after good calls.

**Limits.** This is a baseline model; it does not use other data released in the same month. The Fed's expected
move is set by hand. Not investment advice.
""")
