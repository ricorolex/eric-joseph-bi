"""Synoptic BI: Florida Opportunity Engine.

Ranks Florida's 67 counties for a chosen opportunity model on four pillars: demand growth, economic strength,
supply gap and affordability (cluster models use workforce and cluster strength instead). Scores are percentile
ranks among the counties shown, so they are relative, not absolute.

Data (public, county level, fetched live and cached for a week):
  * Census ACS 5-year: population, households, children under 5, people 65+, income, education, rent, home value
    (latest period and five years earlier)
  * Census County Business Patterns: businesses (establishments) and jobs by industry (latest year and five earlier)
  * BEA Regional: real GDP and per-person income
A source that fails is shown as unavailable and the pillars that depend on it are left out, never guessed.

Keys: CENSUS_API_KEY (recommended), BEA_API_KEY (GDP and income). Not investment advice.
"""
from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from html import escape

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

try:
    st.set_page_config(page_title="Opportunity engine · Synoptic BI", layout="wide")
except Exception:  # noqa: BLE001
    pass

STATE = "12"
TIMEOUT = 60
TTL = 7 * 24 * 3600
CENSUS = "https://api.census.gov/data"
BEA_URL = "https://apps.bea.gov/api/data"
TOPO_URL = "https://cdn.jsdelivr.net/npm/vega-datasets@2/data/us-10m.json"
UA = {"User-Agent": "SynopticBI/1.0 (public economic data dashboard)"}
TIERS = [(80, "Exceptional"), (65, "Strong"), (50, "Solid"), (35, "Moderate"), (0, "Weak")]
TIER_COLORS = {"Exceptional": "#0b1f3a", "Strong": "#0e7490", "Solid": "#3a8fa3", "Moderate": "#b7791f", "Weak": "#9b2c2c"}
PILLARS = ["Demand", "Economy", "Supply gap", "Affordability"]

# ------------------------------------------------------------------------------------------------ models
# base: the demand base the supply is measured against. kind="cluster": an existing concentration is a plus.
MODELS = {
    "Emerging regional markets": dict(
        blurb="Places where people and jobs grow faster than the business base. Worth deeper real estate or "
              "acquisition research.",
        codes=["00"], supply_name="employer businesses", base="pop", base_label="1,000 residents", per=1000,
        base_growth="pop_growth", extra=[],
        missing=["Commercial rents, vacancy and construction pipeline", "Business-for-sale listings and prices",
                 "Local incentives and infrastructure plans"],
        next=["Compare commercial vacancy and rent growth in the top three counties.",
              "Talk to each county's economic development office about the pipeline.",
              "Screen business-for-sale listings in the top counties."]),
    "Retail (all stores)": dict(
        blurb="Household growth and income against the number of retail stores of every kind.",
        codes=["44-45"], supply_name="retail stores", base="households", base_label="10,000 households", per=10000,
        base_growth="hh_growth", extra=["med_income"],
        missing=["Taxable sales by county (Florida Department of Revenue)", "Retail vacancy and rents by corridor",
                 "Online share of local spending"],
        next=["Pull taxable sales by county from the Florida Department of Revenue.",
              "Switch to Grocery or Pharmacies to see which store types are thin.",
              "Get rent and vacancy quotes for two or three corridors."]),
    "Grocery stores": dict(
        blurb="Households and income against grocery and convenience stores.",
        codes=["4451"], supply_name="grocery and convenience stores", base="households",
        base_label="10,000 households", per=10000, base_growth="hh_growth", extra=["med_income"],
        missing=["Store sizes (one supermarket is not one corner store)", "USDA food-access tracts",
                 "Planned openings by major chains"],
        next=["Overlay USDA food-access tracts for the top counties.",
              "Separate supermarkets from convenience stores locally; Census counts them together.",
              "Check county site plans for new grocery anchors."]),
    "Pharmacies": dict(
        blurb="Older and growing populations against pharmacies. Closures by national chains can open gaps.",
        codes=["456110", "446110"], supply_name="pharmacies and drug stores", base="pop",
        base_label="10,000 residents", per=10000, base_growth="pop_growth", extra=["age65_share"],
        missing=["Recent and announced chain closures", "Prescriptions filled per county (Medicare Part D)",
                 "Independent vs. chain split"],
        next=["Check announced closures in the top counties.", "Size prescription volume with Medicare Part D data.",
              "Talk to an independent-pharmacy buying group about unit economics."]),
    "Restaurants": dict(
        blurb="Population and income growth against restaurants and bars.",
        codes=["722"], supply_name="restaurants and bars", base="pop", base_label="10,000 residents", per=10000,
        base_growth="pop_growth", extra=["med_income"],
        missing=["Tourist visits by county (Visit Florida)", "Restaurant rents and labor availability",
                 "Delivery-app demand"],
        next=["Add tourism counts for coastal counties.", "Walk two corridors in the top county.",
              "Compare average check sizes with local income."]),
    "Health care clinics": dict(
        blurb="Older and growing populations against doctors' offices and outpatient clinics.",
        codes=["621"], supply_name="outpatient health care providers", base="pop", base_label="10,000 residents",
        per=10000, base_growth="pop_growth", extra=["age65_share"],
        missing=["Physician shortage areas (HRSA)", "Insurance mix (Medicare, Medicaid, private)",
                 "Hospital system expansion plans"],
        next=["Check HRSA shortage designations for the top counties.", "Map the insurance mix.",
              "Talk to local hospital systems about referral gaps."]),
    "Child care": dict(
        blurb="Growing families and incomes against child day care providers.",
        codes=["6244"], supply_name="child day care providers", base="u5", base_label="1,000 children under 5",
        per=1000, base_growth="u5_growth", extra=["med_income"],
        missing=["Licensed capacity and waitlists (Florida DCF)", "Share of parents working outside the home",
                 "Tuition and staff wages"],
        next=["Pull licensed capacity from Florida DCF for the top counties.", "Compare tuition with local income.",
              "Check zoning and licensing timelines."]),
    "Home services": dict(
        blurb="Household growth against cleaning, landscaping and HVAC/plumbing businesses.",
        codes=["5617", "2382"], supply_name="building services and equipment contractors", base="households",
        base_label="10,000 households", per=10000, base_growth="hh_growth", extra=[],
        missing=["Owner-occupied share and age of homes", "Prices and labor availability",
                 "Online review counts as a proxy for competitor size"],
        next=["Check housing-permit trends for the top counties.", "Survey prices from 5–10 local competitors.",
              "Test demand with a small local ad campaign."]),
    "Personal care": dict(
        blurb="Population and income against salons, barbers and similar businesses.",
        codes=["8121"], supply_name="personal care businesses", base="pop", base_label="10,000 residents", per=10000,
        base_growth="pop_growth", extra=["med_income"],
        missing=["Retail rents in target corridors", "Foot-traffic data", "Booth-rental vs. employee economics"],
        next=["Count competitors along the main corridors.", "Get retail rent quotes.",
              "Model chair use against local prices."]),
    "Banking and credit": dict(
        blurb="Population and business growth against bank and credit union offices.",
        codes=["5221"], supply_name="bank and credit union offices", base="pop", base_label="10,000 residents",
        per=10000, base_growth="pop_growth", extra=["med_income"],
        missing=["Deposits by branch (see Branches & small businesses)", "Unbanked households (FDIC survey)",
                 "Small-business lending by bank (CRA data)"],
        next=["Open Branches & small businesses for the top counties' ZIP codes.",
              "Check deposit share and concentration.", "Compare with CRA small-business lending."]),
    "Aerospace": dict(
        kind="cluster", blurb="Where aerospace manufacturing and aircraft maintenance are concentrated and growing, "
                              "with a workforce to support them.",
        codes=["3364", "488190"], supply_name="aerospace manufacturers and aircraft maintenance businesses",
        base="pop", base_label="10,000 residents", per=10000, base_growth="pop_growth", extra=[],
        missing=["Federal aerospace and defense contracts by county (USAspending.gov)",
                 "Launch activity and spaceport plans (Space Florida)", "Certified mechanics and cleared workers",
                 "Airport and industrial land"],
        next=["Pull USAspending.gov contracts by county.", "Talk to Space Florida and county economic development.",
              "Check college aerospace training programs."]),
    "Manufacturing": dict(
        kind="cluster", blurb="Where manufacturing is concentrated and growing, with a workforce and costs that "
                              "can support a plant.",
        codes=["31-33"], supply_name="manufacturers", base="pop", base_label="10,000 residents", per=10000,
        base_growth="pop_growth", extra=[],
        missing=["Industrial land and rents", "Electricity and water rates", "Port, rail and interstate access",
                 "Training capacity"],
        next=["Get industrial availability from broker reports.", "Compare utility rates.",
              "Check FloridaMakes and the local workforce board."]),
}

METRIC_LABELS = {
    "pop_growth": "Population growth, 5 yrs", "hh_growth": "Household growth, 5 yrs",
    "u5_growth": "Children under 5, growth", "med_income": "Median household income", "age65_share": "Share 65+",
    "ba_share": "Bachelor's degree or higher", "gdp_growth": "Real GDP growth", "pcinc_growth": "Income per person, growth",
    "pcinc": "Income per person", "base_per_biz": "Demand per business", "gap_growth": "Demand growth minus business growth",
    "lq": "Concentration vs Florida (1 = average)", "biz_growth": "Business growth, 5 yrs",
    "rent": "Median rent", "home_value": "Median home value",
}


# ------------------------------------------------------------------------------------------------ helpers
def secret(name: str) -> str | None:
    v = os.environ.get(name)
    if not v:
        try:
            v = st.secrets.get(name)
        except Exception:  # noqa: BLE001
            v = None
    return str(v).strip() if v else None


def scrub(exc) -> str:
    return re.sub(r"(key|UserID)=[^&\s]+", r"\1=***", str(exc))[:300]


def census(path: str, params: dict) -> pd.DataFrame:
    key = secret("CENSUS_API_KEY")
    if key:
        params = {**params, "key": key}
    r = requests.get(f"{CENSUS}/{path}", params=params, headers=UA, timeout=TIMEOUT)
    r.raise_for_status()
    rows = r.json()
    return pd.DataFrame(rows[1:], columns=rows[0])


ACS_VARS = {"pop": "B01003_001E", "households": "B11001_001E", "med_income": "B19013_001E", "rent": "B25064_001E",
            "home_value": "B25077_001E", "edu_total": "B15003_001E"}
U5 = ["B01001_003E", "B01001_027E"]
A65 = [f"B01001_0{n}E" for n in range(20, 26)] + [f"B01001_0{n}E" for n in range(44, 50)]
BA = ["B15003_022E", "B15003_023E", "B15003_024E", "B15003_025E"]


@st.cache_data(ttl=TTL, show_spinner=False)
def fetch_acs(year: int) -> pd.DataFrame:
    cols = list(ACS_VARS.values()) + U5 + A65 + BA
    df = census(f"{year}/acs/acs5", {"get": "NAME," + ",".join(cols), "for": "county:*", "in": f"state:{STATE}"})
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df[c] = df[c].where(df[c] >= 0)
    out = pd.DataFrame({"fips": df["state"] + df["county"],
                        "county": df["NAME"].str.replace(" County, Florida", "", regex=False)
                                            .str.replace(", Florida", "", regex=False)})
    for k, v in ACS_VARS.items():
        out[k] = df[v]
    out["u5"] = df[U5].sum(axis=1)
    out["age65_share"] = df[A65].sum(axis=1) / df[ACS_VARS["pop"]]
    out["ba_share"] = df[BA].sum(axis=1) / df[ACS_VARS["edu_total"]]
    return out.drop(columns="edu_total")


@st.cache_data(ttl=TTL, show_spinner=False)
def fetch_cbp(year: int, code: str) -> pd.DataFrame:
    """Establishments and jobs by county for one NAICS code (tries 2022 then 2017 industry codes)."""
    last = None
    for var in ("NAICS2022", "NAICS2017"):
        try:
            df = census(f"{year}/cbp", {"get": "ESTAB,EMP", "for": "county:*", "in": f"state:{STATE}", var: code,
                                        "LFO": "001", "EMPSZES": "001"})
            out = pd.DataFrame({"fips": df["state"] + df["county"],
                                "estab": pd.to_numeric(df["ESTAB"], errors="coerce"),
                                "emp": pd.to_numeric(df["EMP"], errors="coerce")})
            return out.groupby("fips", as_index=False).sum(min_count=1)
        except Exception as exc:  # noqa: BLE001
            last = exc
    raise RuntimeError(scrub(last))


@st.cache_data(ttl=TTL, show_spinner=False)
def fetch_bea(table: str, line: int) -> pd.DataFrame:
    key = secret("BEA_API_KEY")
    if not key:
        raise RuntimeError("BEA_API_KEY is not set")
    r = requests.get(BEA_URL, params={"UserID": key, "method": "GetData", "datasetname": "Regional", "TableName": table,
                                      "LineCode": str(line), "GeoFips": "COUNTY", "Year": "LAST10",
                                      "ResultFormat": "JSON"}, headers=UA, timeout=TIMEOUT)
    r.raise_for_status()
    data = r.json()["BEAAPI"]["Results"]["Data"]
    df = pd.DataFrame(data)
    df = df[df["GeoFips"].str.startswith(STATE) & (df["GeoFips"] != STATE + "000")]
    df["v"] = pd.to_numeric(df["DataValue"].astype(str).str.replace(",", ""), errors="coerce")
    df["year"] = pd.to_numeric(df["TimePeriod"], errors="coerce")
    return df[["GeoFips", "year", "v"]].rename(columns={"GeoFips": "fips"})


def first_working(years, fn, *args):
    err = None
    for y in years:
        try:
            return fn(y, *args), y, None
        except Exception as exc:  # noqa: BLE001
            err = exc
    return None, None, err


def load_base():
    status, out = [], {}
    now = datetime.now(timezone.utc).year

    def note(src, feeds, ok, detail):
        status.append({"Source": src, "Feeds": feeds, "State": "Live" if ok else "Unavailable", "Detail": detail})

    acs, ay, err = first_working(range(now - 1, now - 5, -1), fetch_acs)
    if acs is not None:
        old, oy, err2 = first_working([ay - 5], fetch_acs)
        out.update(acs=acs, acs_old=old)
        note("Census ACS 5-year", "People, households, income, education, rent, home value", True,
             f"{ay - 4}–{ay}" + (f" vs {oy - 4}–{oy}" if old is not None else f"; earlier period unavailable ({scrub(err2)})"))
    else:
        note("Census ACS 5-year", "People, households, income, education, rent, home value", False, scrub(err))
    out["cbp_year"] = None
    for y in range(now - 2, now - 6, -1):
        try:
            fetch_cbp(y, "00")
            out["cbp_year"] = y
            break
        except Exception as exc:  # noqa: BLE001
            err = exc
    note("Census County Business Patterns", "Businesses and jobs by industry", out["cbp_year"] is not None,
         f"{out['cbp_year']} vs {out['cbp_year'] - 5}" if out["cbp_year"] else scrub(err))
    for table, line, store, name in (("CAGDP9", 1, "gdp", "Real GDP"), ("CAINC1", 3, "pcinc", "Income per person")):
        try:
            out[store] = fetch_bea(table, line)
            note(f"BEA {table}", name, True, "county level, last 10 years")
        except Exception as exc:  # noqa: BLE001
            note(f"BEA {table}", name, False, scrub(exc))
    out["status"] = pd.DataFrame(status)
    return out


def growth(df: pd.DataFrame, years: int = 5) -> pd.Series:
    """Annualized growth over the last `years` years per county, from a BEA long table."""
    def one(g):
        g = g.dropna().sort_values("year")
        g = g[g["year"] >= g["year"].max() - years]
        if len(g) < 2 or g["v"].iloc[0] <= 0:
            return np.nan
        n = g["year"].iloc[-1] - g["year"].iloc[0]
        return (g["v"].iloc[-1] / g["v"].iloc[0]) ** (1 / n) - 1 if n else np.nan
    return pd.Series({f: one(g) for f, g in df.groupby("fips")}, dtype=float)


def supply(code_list, year):
    frames = []
    for c in dict.fromkeys(code_list):  # unique, in order
        try:
            frames.append(fetch_cbp(year, c))
        except Exception:  # noqa: BLE001
            continue
    if not frames:
        return None
    return pd.concat(frames).groupby("fips", as_index=False).sum(min_count=1)


def build(data: dict, model: dict) -> pd.DataFrame:
    a = data["acs"].copy()
    if data.get("acs_old") is not None:
        o = data["acs_old"].set_index("fips")
        for col, g in (("pop", "pop_growth"), ("households", "hh_growth"), ("u5", "u5_growth")):
            a[g] = a[col] / a["fips"].map(o[col]) - 1
    df = a.set_index("fips")
    if "gdp" in data:
        df["gdp_growth"] = growth(data["gdp"])
    if "pcinc" in data:
        pc = data["pcinc"]
        df["pcinc"] = pc[pc["year"] == pc["year"].max()].set_index("fips")["v"]
        df["pcinc_growth"] = growth(pc)
    y = data.get("cbp_year")
    if y:
        codes = model["codes"]
        now_s, old_s = supply(codes, y), supply(codes, y - 5)
        if now_s is not None:
            df["biz"] = now_s.set_index("fips")["estab"]
            df["jobs"] = now_s.set_index("fips")["emp"]
            df["base_per_biz"] = df[model["base"]] / df["biz"].clip(lower=1)
            if old_s is not None:
                df["biz_growth"] = df["biz"] / old_s.set_index("fips")["estab"] - 1
                if model["base_growth"] in df:
                    df["gap_growth"] = df[model["base_growth"]] - df["biz_growth"]
            if model.get("kind") == "cluster":
                total = supply(["00"], y)
                if total is not None:
                    tot = total.set_index("fips")["estab"]
                    share = df["biz"] / tot
                    df["lq"] = share / (df["biz"].sum() / tot.sum())
    return df.reset_index()


def pillar_metrics(model: dict) -> dict:
    """Metric -> (pillar, direction). +1 = higher is better, -1 = lower is better."""
    m = {}
    if model.get("kind") == "cluster":
        m.update({"pop_growth": ("Demand", 1), "ba_share": ("Demand", 1),
                  "lq": ("Supply gap", 1), "biz_growth": ("Supply gap", 1)})
    else:
        m[model["base_growth"]] = ("Demand", 1)
        for e in model["extra"]:
            m[e] = ("Demand", 1)
        m.update({"base_per_biz": ("Supply gap", 1), "gap_growth": ("Supply gap", 1)})
    m.update({"gdp_growth": ("Economy", 1), "pcinc_growth": ("Economy", 1), "pcinc": ("Economy", 1),
              "rent": ("Affordability", -1), "home_value": ("Affordability", -1)})
    return m


def score(df: pd.DataFrame, metrics: dict, weights: dict, min_pop: int) -> pd.DataFrame:
    v = df[df["pop"] >= min_pop].copy()
    for pillar in PILLARS:
        cols = [m for m, (p, _) in metrics.items() if p == pillar and m in v and v[m].notna().sum() >= 3]
        if not cols:
            v[pillar] = np.nan
            continue
        ranks = [(v[c] * d).rank(pct=True) * 100 for c, (p, d) in ((c, metrics[c]) for c in cols)]
        v[pillar] = pd.concat(ranks, axis=1).mean(axis=1)
    avail = [p for p in PILLARS if v[p].notna().any() and weights.get(p, 0) > 0]
    wsum = sum(weights[p] for p in avail) or 1
    v["score"] = sum(v[p].fillna(v[p].median()) * weights[p] for p in avail) / wsum if avail else np.nan
    v["score"] = v["score"].rank(pct=True) * 100
    v["tier"] = v["score"].map(lambda s: next(lbl for lo, lbl in TIERS if s >= lo) if pd.notna(s) else "n/a")
    v = v.sort_values("score", ascending=False).reset_index(drop=True)
    v.insert(0, "rank", v.index + 1)
    v.attrs["pillars_used"] = avail
    return v


BASE_NOUN = {"pop": "Residents", "households": "Households", "u5": "Children under 5"}


def per_biz_label(model):
    return f"{BASE_NOUN[model['base']]} per business"


def fmt(v, kind):
    if v is None or pd.isna(v):
        return "—"
    return {"pct": f"{v * 100:+.1f}%", "share": f"{v * 100:.1f}%", "usd": f"${v:,.0f}", "x": f"{v:.2f}",
            "num": f"{v:,.0f}"}[kind]


KIND = {"pop_growth": "pct", "hh_growth": "pct", "u5_growth": "pct", "med_income": "usd", "age65_share": "share",
        "ba_share": "share", "gdp_growth": "pct", "pcinc_growth": "pct", "pcinc": "usd", "base_per_biz": "num",
        "gap_growth": "pct", "lq": "x", "biz_growth": "pct", "rent": "usd", "home_value": "usd"}


# ------------------------------------------------------------------------------------------------ page
st.markdown('<div class="ph"><div class="ph-crumb">Synoptic BI · Markets</div>'
            '<div class="ph-title">Opportunity engine</div>'
            '<div class="ph-sub">Which Florida counties show demand growing faster than the businesses that serve it? '
            'A screening tool: it ranks places for further research and does not judge individual deals.</div></div>',
            unsafe_allow_html=True)

c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
model_name = c1.selectbox("What are you looking for?", list(MODELS), key="oe_model")
model = MODELS[model_name]
min_pop = c2.select_slider("Smallest county to include", [0, 25_000, 50_000, 100_000, 250_000], 50_000,
                           format_func=lambda x: f"{x:,} residents", key="oe_minpop")
st.caption(model["blurb"])
labels = {"Demand": "Workforce", "Supply gap": "Cluster strength"} if model.get("kind") == "cluster" else {}
L = lambda p: labels.get(p, p)  # noqa: E731

with st.expander("Adjust what matters (weights)"):
    w1, w2, w3, w4 = st.columns(4)
    raw = {"Demand": w1.slider(L("Demand"), 0, 100, 35, 5, key="oe_w1"),
           "Economy": w2.slider("Economy", 0, 100, 25, 5, key="oe_w2"),
           "Supply gap": w3.slider(L("Supply gap"), 0, 100, 25, 5, key="oe_w3"),
           "Affordability": w4.slider("Affordability", 0, 100, 15, 5, key="oe_w4")}
    if sum(raw.values()) == 0:
        st.info("All weights are zero, so equal weights are used.")
        raw = {p: 25 for p in PILLARS}
    total = sum(raw.values())
    weights = {k: v / total for k, v in raw.items()}
    st.caption("Rescaled to 100%: " + " · ".join(f"{L(k)} {v:.0%}" for k, v in weights.items()))
    if st.button("Refresh data", key="oe_refresh"):
        for fn in (fetch_acs, fetch_cbp, fetch_bea):
            fn.clear()
        st.rerun()

with st.spinner("Loading Census and BEA data… the first load can take a minute."):
    data = load_base()

if "acs" not in data:
    st.error("Census population data couldn't be loaded, and every pillar depends on it. Check `CENSUS_API_KEY` "
             "in Render > Environment, then use Refresh data.")
    st.dataframe(data["status"], hide_index=True, width="stretch")
    st.stop()

metrics = pillar_metrics(model)
full = build(data, model)
view = score(full, metrics, weights, min_pop)
if view.empty:
    st.warning("No counties match. Lower the smallest-county setting.")
    st.stop()
missing_src = data["status"][data["status"]["State"] != "Live"]
if len(missing_src):
    st.warning(f"{len(missing_src)} data source(s) unavailable, so scores use the pillars that have data. "
               "See Data & method.")

top = view.iloc[0]
k1, k2, k3, k4 = st.columns(4)
for col, lab, val, sub in ((k1, "Top county", str(top["county"]), f"{top['tier']} · {top['score']:.0f} / 100"),
                           (k2, "Counties scored", f"{len(view)}", f"of {len(full)} in Florida"),
                           (k3, "Demand per business, top county", fmt(top.get("base_per_biz"), "num"),
                            per_biz_label(model).lower() + f" ({model['supply_name']})"),
                           (k4, "Pillars used", f"{len(view.attrs['pillars_used'])} of 4",
                            ", ".join(L(p) for p in view.attrs["pillars_used"]))):
    col.markdown(f'<div class="kpi"><div class="kpi-label">{escape(lab)}</div><div class="kpi-value">{escape(val)}</div>'
                 f'<div class="kpi-sub">{escape(sub)}</div></div>', unsafe_allow_html=True)
st.write("")

t_rank, t_map, t_profile, t_method = st.tabs(["Ranking", "Map", "County profile", "Data & method"])

with t_rank:
    n = min(15, len(view))
    chart_df = view.head(n)[["county", "score", "tier"]]
    st.altair_chart(alt.Chart(chart_df).mark_bar(cornerRadiusEnd=5, height=18).encode(
        x=alt.X("score:Q", title="Opportunity score (0–100, relative)", scale=alt.Scale(domain=[0, 100])),
        y=alt.Y("county:N", sort="-x", title=None, axis=alt.Axis(labelLimit=180)),
        color=alt.Color("tier:N", scale=alt.Scale(domain=list(TIER_COLORS), range=list(TIER_COLORS.values())),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=["county", alt.Tooltip("score:Q", format=".0f"), "tier"]).properties(height=28 * n + 40), width="stretch")
    cols = ["rank", "county", "score", "tier"] + [p for p in PILLARS if p in view] + \
           [m for m in metrics if m in view] + ["pop", "biz"]
    cols = [c for c in dict.fromkeys(cols) if c in view]
    cc = st.column_config
    conf = {"rank": cc.NumberColumn("#", width="small"), "county": cc.TextColumn("County"),
            "score": cc.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f"), "tier": cc.TextColumn("Rating"),
            "pop": cc.NumberColumn("Residents", format="%d"), "biz": cc.NumberColumn(model["supply_name"].capitalize(), format="%d")}
    for p in PILLARS:
        conf[p] = cc.NumberColumn(L(p), format="%.0f")
    show = view[cols].copy()
    for m in metrics:
        if m in show:
            k = KIND[m]
            if k in ("pct", "share"):
                show[m] = show[m] * 100
                conf[m] = cc.NumberColumn(METRIC_LABELS[m], format="%.1f%%")
            elif k == "usd":
                conf[m] = cc.NumberColumn(METRIC_LABELS[m], format="$%d")
            else:
                conf[m] = cc.NumberColumn(per_biz_label(model) if m == "base_per_biz" else METRIC_LABELS[m],
                                          format="%.2f" if k == "x" else "%d")
    st.dataframe(show, hide_index=True, width="stretch", column_config=conf, height=min(80 + 36 * len(show), 560))
    st.download_button("Download ranking (CSV)", view[cols].to_csv(index=False).encode(),
                       file_name=f"opportunity_{re.sub(r'[^a-z]+', '_', model_name.lower())}.csv", mime="text/csv",
                       icon=":material/download:")
    st.caption("Scores rank counties against each other on the factors and weights shown. Differences under about "
               "5 points are not meaningful.")

with t_map:
    geo = view[["fips", "county", "score", "tier"]].copy()
    geo["id"] = geo["fips"].astype(int)
    counties = alt.topo_feature(TOPO_URL, "counties")
    base = alt.Chart(counties).mark_geoshape(stroke="white", strokeWidth=0.6, fill="#e5e9f0").transform_filter(
        "datum.id >= 12000 && datum.id < 13000")
    layer = alt.Chart(counties).mark_geoshape(stroke="white", strokeWidth=0.6).encode(
        color=alt.Color("score:Q", title="Score", scale=alt.Scale(domain=[0, 100], range=["#e0f1f4", "#0e7490", "#0b1f3a"])),
        tooltip=[alt.Tooltip("county:N", title="County"), alt.Tooltip("score:Q", format=".0f"), "tier:N"]
    ).transform_filter("datum.id >= 12000 && datum.id < 13000").transform_lookup(
        lookup="id", from_=alt.LookupData(geo, "id", ["county", "score", "tier"]))
    st.altair_chart((base + layer).project("albersUsa").properties(height=480), width="stretch")
    st.caption("Darker = higher score. Grey counties are below the smallest-county setting.")

with t_profile:
    pick = st.selectbox("County", list(view["county"]), key="oe_pick")
    r = view[view["county"] == pick].iloc[0]
    fl_med = full.median(numeric_only=True)
    st.markdown(f'<div class="plain"><b>{escape(pick)}</b> ranks #{int(r["rank"])} of {len(view)} for '
                f'<b>{escape(model_name.lower())}</b> ({escape(r["tier"])}, {r["score"]:.0f}/100).</div>',
                unsafe_allow_html=True)
    st.write("")
    pdf = pd.DataFrame({"Pillar": [L(p) for p in PILLARS if pd.notna(r.get(p))],
                        "Score": [r[p] for p in PILLARS if pd.notna(r.get(p))]})
    left, right = st.columns([1, 1.2], gap="large")
    with left:
        st.markdown('<div class="section-title">Pillar scores</div>', unsafe_allow_html=True)
        st.altair_chart(alt.Chart(pdf).mark_bar(cornerRadiusEnd=5, height=22, color="#0e7490").encode(
            x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 100]), title="0–100, relative to other counties"),
            y=alt.Y("Pillar:N", sort=None, title=None), tooltip=["Pillar", alt.Tooltip("Score:Q", format=".0f")]
        ).properties(height=40 * len(pdf) + 30), width="stretch")
        strong = [L(p) for p in PILLARS if pd.notna(r.get(p)) and r[p] >= 70]
        weak = [L(p) for p in PILLARS if pd.notna(r.get(p)) and r[p] < 35]
        bits = []
        if strong:
            bits.append("strongest on " + " and ".join(s.lower() for s in strong))
        if weak:
            bits.append("weakest on " + " and ".join(w.lower() for w in weak))
        if bits:
            st.markdown(f'<div class="plain"><b>In plain English:</b> {escape(pick)} is {escape("; ".join(bits))}.</div>',
                        unsafe_allow_html=True)
    with right:
        st.markdown('<div class="section-title">Key numbers vs the Florida median county</div>', unsafe_allow_html=True)
        rows = []
        for m in [*metrics, "pop", "biz"]:
            if m in r and pd.notna(r[m]):
                kind = KIND.get(m, "num")
                lab = METRIC_LABELS.get(m, {"pop": "Residents", "biz": model["supply_name"].capitalize()}.get(m, m))
                if m == "base_per_biz":
                    lab = per_biz_label(model)
                rows.append({"Measure": lab, pick: fmt(r[m], kind), "Florida median": fmt(fl_med.get(m), kind)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown('<div class="section-title">Not in the data yet: check before deciding</div>', unsafe_allow_html=True)
        st.markdown("\n".join(f"- {x}" for x in model["missing"]))
    with b:
        st.markdown('<div class="section-title">Next steps</div>', unsafe_allow_html=True)
        st.markdown("\n".join(f"{i}. {x}" for i, x in enumerate(model["next"], 1)))

with t_method:
    st.dataframe(data["status"], hide_index=True, width="stretch")
    pills = "; ".join(f"**{L(p)}**: " + ", ".join(METRIC_LABELS[m] + (" (lower is better)" if d < 0 else "")
                                                for m, (pp, d) in metrics.items() if pp == p) for p in PILLARS)
    st.markdown(
        f"**How the score works.** Each measure is turned into a percentile among the counties shown (0 = lowest, "
        f"100 = highest, flipped where lower is better), measures are averaged within each pillar, and pillars are "
        f"combined with your weights. The final score is ranked again, so it runs from 0 to 100.\n\n{pills}.\n\n"
        f"**Supply** counts {model['supply_name']} (employer locations, Census County Business Patterns; sole "
        "proprietors without employees are not counted). Growth compares the latest year with five years earlier.\n\n"
        "**Limits.** County averages hide differences between neighborhoods: use the ZIP-level Market finder and "
        "Branches pages for the top counties. Not investment advice.")
