"""Synoptic BI: Fed decision impact.

Shows how a Fed rate decision is likely to feed through to borrowing costs, households and business over the
next 3 and 12 months. Starting levels are live from FRED; the effects use the rules of thumb in SENS below
(typical past responses, scaled by the size of the move and by the surprise versus what was expected).
Not investment advice.
"""
from datetime import timedelta
from html import escape

import pandas as pd
import streamlit as st

import macro_core as mc

try:
    st.set_page_config(page_title="Fed decision impact · Synoptic BI", layout="wide")
except Exception:  # noqa: BLE001
    pass

# Effects per 1.00 pt (100 bps): (3-month per move, 3-month per surprise, 12-month per move, 12-month per surprise,
# 3-month range ±, 12-month range ±). "Move" = the rate change itself; "surprise" = move minus what was expected.
# Units: percentage points, except where the indicator is a % change (business loans, permits, peso: %).
SENS = {
    "fed":      (1.00, 0.00, 1.00, 0.00, 0.00, 0.50),
    "prime":    (1.00, 0.00, 1.00, 0.00, 0.00, 0.50),
    "card":     (0.90, 0.00, 1.00, 0.00, 0.20, 0.50),
    "mortgage": (0.15, 0.35, 0.25, 0.50, 0.25, 0.50),
    "auto":     (0.30, 0.00, 0.50, 0.00, 0.20, 0.40),
    "spend":    (0.00, -0.10, 0.00, -0.50, 0.40, 0.70),
    "delinq":   (0.00, 0.05, 0.00, 0.30, 0.10, 0.30),
    "unemp":    (0.00, 0.05, 0.00, 0.30, 0.15, 0.35),
    "infl":     (0.00, -0.02, 0.00, -0.20, 0.30, 0.60),
    "bizloans": (0.00, -0.30, 0.00, -1.50, 1.00, 2.00),
    "permits":  (-1.00, -2.00, -4.00, -8.00, 6.00, 12.00),
    "peso":     (0.00, -3.00, 0.00, -4.00, 3.00, 6.00),
}
# Fallback starting levels when FRED is unavailable (shown as sample).
FALLBACK = {"fed": 4.00, "card": 21.2, "mortgage": 6.05, "auto": 7.5, "spend": 2.1, "delinq": 3.1, "unemp": 4.5,
            "infl": 2.9, "bizloans": 2.4, "permits": -3.0, "peso": 0.0}

mc.header("Macro", "What does the Fed's decision mean for you?",
          "How rates, spending, credit and housing are likely to move over the next year.")

FED = mc.fed_state(mc.fed_token())
last_m, next_m = FED["last_meeting"], FED["next_meeting"]
exp = mc.FOMC_EXPECTED_BPS
recent = bool(last_m and mc.NOW - last_m < timedelta(days=7) and FED["last_change_bps"] is not None)


def describe(bps: float) -> str:
    return "hold" if bps == 0 else (f"cut {abs(bps)/100:.2f} pt" if bps < 0 else f"raise {bps/100:.2f} pt")


SCEN = {"Cut 0.50 pt": -50, "Cut 0.25 pt": -25, "Hold": 0, "Raise 0.25 pt": 25}
actual_bps = FED["last_change_bps"] if recent else None
if recent:
    st.markdown(
        f'<div style="background:#0b1f3a;color:#fff;border-radius:12px;padding:12px 16px;font-size:.92rem">'
        f'<span style="background:#0e7490;border-radius:999px;padding:2px 10px;font-weight:600;font-size:.78rem;'
        f'margin-right:8px">LATEST</span><b>Fed decision, {last_m:%b %d}:</b> {escape(describe(actual_bps))} to '
        f'{FED["lower"]:.2f}–{FED["upper"]:.2f}%. Expected beforehand: {escape(describe(exp))}.</div>',
        unsafe_allow_html=True)
else:
    nxt = f"{next_m:%A %b %d} at 2:00 pm ET" if next_m else "not scheduled"
    st.markdown(
        f'<div style="background:#0b1f3a;color:#fff;border-radius:12px;padding:12px 16px;font-size:.92rem">'
        f'<span style="background:#0e7490;border-radius:999px;padding:2px 10px;font-weight:600;font-size:.78rem;'
        f'margin-right:8px">NEXT</span><b>Fed decision {escape(nxt)}.</b> Expected: {escape(describe(exp))}. '
        f'This page switches to the actual decision once FRED posts the new target range.</div>',
        unsafe_allow_html=True)
st.write("")

labels = list(SCEN)
default = next((k for k, v in SCEN.items() if v == (actual_bps if recent else exp)), "Hold")
choice = st.segmented_control("The Fed decides to", labels, default=default, key="fi_choice") or default
if recent and SCEN[choice] == actual_bps:
    st.caption("Showing the actual decision. Pick another option to see what the alternatives would have meant.")
move = SCEN[choice]
surprise = move - exp
m, u = move / 100, surprise / 100

# ---------------------------------------------------------------- starting levels
sample = not mc.FRED_KEY
upper_now = FED["upper"] if FED["upper"] is not None else FALLBACK["fed"]
start_fed = upper_now - (actual_bps / 100 if recent else 0)  # level before this decision


def lvl(series, key, kind="level", start="2015-01-01"):
    s = mc.safe_series(series, start)
    if s is None:
        return FALLBACK[key], None
    if kind == "yoy":
        y = mc.yoy(s)
        return (float(y.iloc[-1]), y.index[-1]) if y is not None and len(y) else (FALLBACK[key], None)
    return float(s.iloc[-1]), s.index[-1]


card_now, _ = lvl("TERMCBCCALLNS", "card")
mort_now, _ = lvl("MORTGAGE30US", "mortgage")
auto_now, _ = lvl("RIFLPBCIANM60NM", "auto")
spend_now, _ = lvl("PCEC96", "spend", "yoy")
delinq_now, _ = lvl("DRCCLACBS", "delinq")
unemp_now, _ = lvl("UNRATE", "unemp")
infl_now, _ = lvl("CPIAUCSL", "infl", "yoy")
biz_now, _ = lvl("BUSLOANS", "bizloans", "yoy")
permits = mc.safe_series("FLBPPRIVSA")
if permits is not None and len(permits) >= 24:
    permits_now = (permits.tail(12).sum() / permits.iloc[-24:-12].sum() - 1) * 100
else:
    permits_now = FALLBACK["permits"]
ROWS = [  # (group, label, key, start value, kind) kind: rate = %, pp = % growth, pct = % change, range = fed range
    ("Borrowing costs", "Fed policy rate (top of range)", "fed", start_fed, "rate"),
    ("Borrowing costs", "Prime rate", "prime", start_fed + 3.0, "rate"),
    ("Borrowing costs", "Credit card rate (APR)", "card", card_now, "rate"),
    ("Borrowing costs", "30-year mortgage rate", "mortgage", mort_now, "rate"),
    ("Borrowing costs", "New auto loan rate", "auto", auto_now, "rate"),
    ("Households", "Consumer spending growth (1 yr)", "spend", spend_now, "rate"),
    ("Households", "Credit card delinquencies", "delinq", delinq_now, "rate"),
    ("Households", "Unemployment rate", "unemp", unemp_now, "rate"),
    ("Households", "Inflation (CPI, 1 yr)", "infl", infl_now, "rate"),
    ("Business and markets", "Business loan growth (1 yr)", "bizloans", biz_now, "rate"),
    ("Business and markets", "Florida housing permits (1 yr)", "permits", permits_now, "chg"),
    ("Business and markets", "Mexican peso vs dollar", "peso", 0.0, "chg"),
]


def project(key, start):
    a3m, a3u, a12m, a12u, r3, r12 = SENS[key]
    v3 = start + a3m * m + a3u * u
    v12 = start + a12m * m + a12u * u
    return v3, v12, r3, r12


def fmt(v, kind, digits=2):
    return f"{v:+.{1 if kind == 'chg' else digits}f}%" if kind == "chg" else f"{v:.{digits}f}%"


table = []
for grp, label, key, start, kind in ROWS:
    v3, v12, r3, r12 = project(key, start)
    d = v12 - start
    arrow = "▲" if d > 0.004 else ("▼" if d < -0.004 else "●")
    digits = 1 if key in ("spend", "infl", "bizloans", "unemp") else 2
    table.append({"Group": grp, "Indicator": label, "Now": fmt(start, kind, digits), "In 3 months": fmt(v3, kind, digits),
                  "In 12 months": f"{arrow} {fmt(v12, kind, digits)}",
                  "Range, 12 mo": f"{fmt(v12 - r12, kind, digits)} to {fmt(v12 + r12, kind, digits)}"})
tdf = pd.DataFrame(table)

left, right = st.columns([2.3, 1], gap="large")
with left:
    # Responsive table: five columns on a computer, a compact two-line card per indicator on a phone.
    st.markdown("""<style>
.fi { border:1px solid #e1e8f0; border-radius:12px; overflow:hidden; margin-bottom:14px; }
.fi-g { font-size:.78rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; color:#0e7490; margin:10px 0 6px; }
.fi-r { display:grid; grid-template-columns: minmax(0,2.2fr) repeat(3, minmax(0,1fr)) minmax(0,1.5fr); gap:8px;
        padding:10px 14px; border-top:1px solid #eef2f6; align-items:center; font-size:.95rem; }
.fi-r:first-child { border-top:0; }
.fi-h { background:#f4f7fb; color:#475569; font-size:.8rem; font-weight:600; }
.fi-n { font-weight:600; color:#0b1f3a; }
.fi-v { text-align:right; font-variant-numeric: tabular-nums; }
.fi-b { text-align:right; font-weight:700; }
.fi-x { text-align:right; color:#64748b; font-size:.88rem; }
.fi-l { display:none; }
@media (max-width: 640px) {
  .fi-h { display:none; }
  .fi-r { grid-template-columns: repeat(3, minmax(0,1fr)); row-gap:4px; padding:12px; }
  .fi-n { grid-column: 1 / -1; }
  .fi-v, .fi-b { text-align:left; }
  .fi-x { grid-column: 1 / -1; text-align:left; }
  .fi-l { display:block; font-size:.72rem; color:#64748b; font-weight:500; }
}
</style>""", unsafe_allow_html=True)
    for grp in ("Borrowing costs", "Households", "Business and markets"):
        sub = tdf[tdf["Group"] == grp]
        html = ('<div class="fi-r fi-h"><span>Indicator</span><span class="fi-v">Now</span>'
                '<span class="fi-v">In 3 months</span><span class="fi-v">In 12 months</span>'
                '<span class="fi-x">Likely range, 12 months</span></div>')
        for _, r in sub.iterrows():
            html += (f'<div class="fi-r"><span class="fi-n">{escape(r["Indicator"])}</span>'
                     f'<span class="fi-v"><span class="fi-l">Now</span>{escape(r["Now"])}</span>'
                     f'<span class="fi-v"><span class="fi-l">3 months</span>{escape(r["In 3 months"])}</span>'
                     f'<span class="fi-b"><span class="fi-l">12 months</span>{escape(r["In 12 months"])}</span>'
                     f'<span class="fi-x">Range {escape(r["Range, 12 mo"])}</span></div>')
        st.markdown(f'<div class="fi-g">{grp}</div><div class="fi">{html}</div>', unsafe_allow_html=True)
    st.caption("Shows the effect of this decision alone, starting from today's levels; other news will move these "
               "too. Ranges widen further out." + (" Sample starting levels: FRED_API_KEY is not set." if sample else ""))

    if surprise == 0 and move < 0:
        story = ("the cut was expected, so most of it is already in market rates. Card and business-line rates tied "
                 "to the prime rate fall right away; mortgages barely move. Effects on spending, jobs and home sales "
                 "build over 6 to 12 months.")
    elif surprise == 0 and move == 0:
        story = "a hold was expected, so little changes. Borrowing costs stay where they are for now."
    elif surprise == 0:
        story = "the increase was expected, so prime-linked rates rise but longer-term rates barely react."
    elif surprise > 0:
        story = (f"this is {abs(surprise)/100:.2f} pt tighter than expected. Mortgage rates tick up, the dollar "
                 "firms, spending slows and card delinquencies drift higher over the next year.")
    else:
        story = (f"this is {abs(surprise)/100:.2f} pt easier than expected. Mortgage rates ease, the dollar softens, "
                 "and spending and business borrowing get a lift within a year.")
    mc.plain(escape(story))

with right:
    st.markdown('<div class="section-title">Who feels it, and how</div>', unsafe_allow_html=True)
    easing = surprise < 0 or (surprise == 0 and move < 0)
    tightening = surprise > 0 or (surprise == 0 and move > 0)
    WHO = {
        "easing": [("Retailers and restaurants", "Spending picks up over the next year. Plan inventory and hiring for a modest lift."),
                   ("Real estate and builders", "Lower borrowing costs support a gradual recovery in Florida home sales."),
                   ("Banks and credit unions", "Loan yields fall faster than deposit costs, so margins tighten slightly."),
                   ("Importers from Latin America", "A softer dollar makes US goods cheaper for Latin American buyers.")],
        "neutral": [("Retailers and restaurants", "No change in direction; watch customers who rely on credit cards."),
                    ("Real estate and builders", "Home sales follow mortgage rates, which stay near today's level."),
                    ("Banks and credit unions", "Margins hold; competition for deposits continues."),
                    ("Importers from Latin America", "Currency moves depend on other news, not this decision.")],
        "tightening": [("Retailers and restaurants", "Sales growth slows within a year; protect cash and limit fixed costs."),
                       ("Real estate and builders", "Florida home sales weaken further; be cautious on speculative projects."),
                       ("Banks and credit unions", "Wider margins short term, but set aside more for card and consumer loan losses."),
                       ("Importers from Latin America", "A firmer dollar raises costs for buyers paying in pesos or reais.")],
    }["easing" if easing else "tightening" if tightening else "neutral"]
    for who, txt in WHO:
        st.markdown(f'<div style="background:#f4f7fb;border-radius:10px;padding:10px 12px;margin-bottom:8px;'
                    f'font-size:.88rem;color:#33445c"><b style="color:#0b1f3a">{escape(who)}</b><br>{escape(txt)}</div>',
                    unsafe_allow_html=True)

st.markdown('<div class="section-title">When the effects show up</div>', unsafe_allow_html=True)
t1, t2, t3, t4 = st.columns(4)
for col, color, head, body in ((t1, "#0b1f3a", "Same day", "Prime rate, credit card and business credit line rates"),
                               (t2, "#0e7490", "1 to 3 months", "Mortgage and auto rates, savings rates, the dollar"),
                               (t3, "#5fa8b8", "6 to 12 months", "Consumer spending, home sales, business borrowing"),
                               (t4, "#a9cfd8", "12 to 24 months", "Jobs, inflation, loan delinquencies")):
    col.markdown(f'<div style="border-top:3px solid {color};padding-top:8px;font-size:.88rem"><b>{head}</b><br>'
                 f'<span style="color:#64748b">{body}</span></div>', unsafe_allow_html=True)

with st.expander("Method and assumptions"):
    st.markdown(
        f"**Expected move** at the next meeting: {describe(exp)} (set by hand in `macro_core.py`, FOMC_EXPECTED_BPS). "
        "A decision people expected moves long-term rates and the economy less than a surprise, so each effect is "
        "split into a part that follows the move itself and a part that follows the surprise.\n\n"
        "**Starting levels** come from FRED: Fed target range, credit card and auto loan rates (Fed G.19), Freddie "
        "Mac mortgage rate, real consumer spending, card delinquency rate, unemployment, CPI, business loans, "
        "Florida building permits and the peso exchange rate.\n\n"
        "**Effects** are rules of thumb based on typical past responses, not a live statistical estimate. They are "
        "listed below per 1.00 pt change and can be edited in `pages/Fed_Impact.py` (SENS).")
    names = {k: lbl for _, lbl, k, _, _ in ROWS}
    mc.wide(st.dataframe, pd.DataFrame([{"Indicator": names[k], "3 mo, per move": a, "3 mo, per surprise": b,
                                         "12 mo, per move": c, "12 mo, per surprise": d_, "Range ±, 12 mo": r12}
                                        for k, (a, b, c, d_, _, r12) in SENS.items()]), hide_index=True)
    st.caption("Estimates, not promises, and not investment advice.")
