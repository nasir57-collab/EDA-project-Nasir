"""Interactive EDA dashboard. Run with:  streamlit run app.py"""
import matplotlib.pyplot as plt
import streamlit as st

import charts
import filters as F

st.set_page_config(page_title="COVID-19 Data Dashboard", page_icon="📊", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.5rem;}
      [data-testid="stMetric"] {background:#F0FDFA; border:1px solid #99F6E4; border-radius:10px; padding:10px 14px;}
      [data-testid="stMetricLabel"] p {font-size:0.9rem; color:#115E59;}
      [data-testid="stMetricValue"] {font-size:1.5rem; color:#0F766E;}
      h2, h3 {color:#0F766E;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner="Loading and cleaning data…")
def get_data():
    path = F.find_dataset()
    df, report = F.clean_data(F.load_raw(path))
    return path.name, df, report, F.profile_columns(df)


fname, df, report, prof = get_data()
DATE = prof["date"][0] if prof["date"] else None
NUM, CAT, TEXT = prof["num"], prof["cat"], prof["text"]


def pick(options, *prefs):
    """Index of the first preferred column that exists, else 0 (keeps the app dataset-agnostic)."""
    for p in prefs:
        if p in options:
            return options.index(p)
    return 0


# ------------------------------------------------------------------ sidebar filters
FILTER_KEYS = ["f_date", "f_cat_col", "f_cat", "f_multi_col", "f_multi", "f_num_col", "f_num", "f_na", "f_search"]


def reset_filters():
    for k in FILTER_KEYS:
        st.session_state.pop(k, None)


st.sidebar.title("🔎 Filters")
st.sidebar.button("↺ Reset all filters", on_click=reset_filters, width="stretch")
spec = {}

if DATE:
    lo, hi = df[DATE].min().date(), df[DATE].max().date()
    rng = st.sidebar.date_input("Date range", (lo, hi), min_value=lo, max_value=hi, key="f_date")
    if len(rng) == 2:
        spec["date"] = (DATE, rng[0], rng[1])

st.sidebar.markdown("**Category (dropdown)**")
cat_col = st.sidebar.selectbox("Column", CAT, index=pick(CAT, "continent"), key="f_cat_col", label_visibility="collapsed")
cat_vals = st.sidebar.multiselect(f"{charts.pretty(cat_col)} values", sorted(df[cat_col].dropna().unique()), key="f_cat")
spec["cat"] = (cat_col, cat_vals)

st.sidebar.markdown("**Multi-select**")
multi_col = st.sidebar.selectbox("Column ", TEXT, index=pick(TEXT, "location"), key="f_multi_col", label_visibility="collapsed")
multi_vals = st.sidebar.multiselect(f"{charts.pretty(multi_col)} values", sorted(df[multi_col].dropna().unique()), key="f_multi")
spec["multi"] = (multi_col, multi_vals)

st.sidebar.markdown("**Numeric range**")
num_col = st.sidebar.selectbox("Column  ", NUM, index=pick(NUM, "stringency_index"), key="f_num_col", label_visibility="collapsed")
nlo, nhi = float(df[num_col].min()), float(df[num_col].max())
if nlo < nhi:
    sel = st.sidebar.slider(charts.pretty(num_col), nlo, nhi, (nlo, nhi), key="f_num")
    keep_na = st.sidebar.checkbox("Keep rows with missing values", value=True, key="f_na")
    spec["num"] = (num_col, sel[0], sel[1], keep_na)

st.sidebar.markdown("**Search**")
text = st.sidebar.text_input("Keyword (matches any text column)", key="f_search", placeholder="e.g. united")
spec["search"] = (TEXT, text)

fdf = F.apply_filters(df, spec)

# ------------------------------------------------------------------ chart settings
with st.sidebar.expander("⚙️ Chart settings"):
    metric = st.selectbox("Metric (averages / distributions)", NUM, index=pick(NUM, "new_cases_smoothed_per_million"))
    volume = st.selectbox("Volume (sums / cumulative)", NUM, index=pick(NUM, "new_cases"))
    group = st.selectbox("Group by (category)", CAT, index=pick(CAT, "continent"))
    entity = st.selectbox("Entity column (top-N)", TEXT, index=pick(TEXT, "location"))
    count_col = st.selectbox("Count plot column", CAT, index=pick(CAT, "tests_units", "continent"))
    sx = st.selectbox("Scatter X", NUM, index=pick(NUM, "gdp_per_capita"))
    sy = st.selectbox("Scatter Y", NUM, index=pick(NUM, "life_expectancy"))
    log = st.checkbox("Log scale for skewed charts", value=True)
    heat_cols = st.multiselect("Heatmap / pair-plot columns", NUM, default=NUM[:10])

# ------------------------------------------------------------------ header + KPIs
st.title("📊 COVID-19 Global Data Dashboard")
st.caption(
    f"Explore daily COVID-19 cases, deaths, testing, vaccination and country characteristics from "
    f"Our World in Data (`{fname}`). Use the sidebar to filter — every chart and KPI updates together."
)

k = st.columns(5)
k[0].metric("Records shown", f"{len(fdf):,}", f"{len(fdf) / len(df):.0%} of {len(df):,}", delta_color="off")
k[1].metric(f"Distinct {charts.pretty(entity)}", f"{fdf[entity].nunique():,}")
k[2].metric(f"Avg {charts.pretty(metric)}", f"{fdf[metric].mean():,.2f}" if fdf[metric].notna().any() else "–")
if fdf[metric].notna().any():
    imax = fdf[metric].idxmax()
    imin = fdf.loc[fdf[metric] > 0, metric].idxmin() if (fdf[metric] > 0).any() else imax
    k[3].metric(f"Highest {charts.pretty(metric)}", f"{fdf.at[imax, metric]:,.1f}", str(fdf.at[imax, entity]), delta_color="off")
    k[4].metric("Lowest (non-zero)", f"{fdf.at[imin, metric]:,.2f}", str(fdf.at[imin, entity]), delta_color="off")
else:
    k[3].metric("Highest", "–")
    k[4].metric("Lowest (non-zero)", "–")

if fdf.empty:
    st.warning("No rows match the current filters. Click **Reset all filters** in the sidebar.")


def show(fig):
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def section(title, left, right):
    st.subheader(title)
    c1, c2 = st.columns(2)
    with c1:
        show(left())
    with c2:
        show(right())


# ------------------------------------------------------------------ chart sections
section("1 · Overview: composition and comparison",
        lambda: charts.pie_chart(fdf, group, volume),
        lambda: charts.bar_chart(fdf, entity, metric))
section("2 · Distributions",
        lambda: charts.histogram(fdf, metric, log),
        lambda: charts.count_plot(fdf, count_col))
section("3 · Spread and density by group",
        lambda: charts.box_plot(fdf, group, metric, log),
        lambda: charts.violin_plot(fdf, group, metric, log))
if DATE:
    section("4 · Trends over time",
            lambda: charts.line_chart(fdf, DATE, metric, entity),
            lambda: charts.area_chart(fdf, DATE, volume, group))
section("5 · Relationships",
        lambda: charts.scatter_plot(fdf, sx, sy, group),
        lambda: charts.correlation_heatmap(fdf, heat_cols))

st.subheader("6 · Bonus charts")
b1, b2 = st.columns(2)
with b1:
    show(charts.bubble_chart(fdf, sx, sy, "population" if "population" in NUM else volume, group))
with b2:
    st.caption("Pair plot of the first four columns chosen under *Heatmap / pair-plot columns*")
    show(charts.pair_plot(fdf, heat_cols, group))

# ------------------------------------------------------------------ data section
with st.expander("🧹 Data cleaning report"):
    r = report
    st.write(f"Rows: **{r['rows_before']:,} → {r['rows_after']:,}** · Columns: **{r['cols_before']} → {r['cols_after']}**")
    st.write({k: v for k, v in r.items() if k not in ("missing_by_column", "rows_before", "rows_after", "cols_before", "cols_after")})
    st.write("Missing values per column (%) after cleaning")
    st.bar_chart(r["missing_by_column"])
with st.expander("📄 View filtered data"):
    st.dataframe(fdf.head(1000), width="stretch")
    st.download_button("Download filtered data (CSV)", fdf.to_csv(index=False).encode(), "filtered_data.csv", "text/csv")
