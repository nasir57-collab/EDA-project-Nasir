"""All chart functions (Matplotlib + Seaborn). Each returns a Figure; none touch Streamlit."""
from __future__ import annotations

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PALETTE = ["#0F766E", "#F59E0B", "#2563EB", "#DC2626", "#7C3AED", "#0891B2", "#65A30D", "#DB2777"]
PRIMARY = PALETTE[0]
CMAP = sns.diverging_palette(220, 20, as_cmap=True)
SIZE = (6.4, 4.0)
SAMPLE = 20000

sns.set_theme(style="whitegrid", palette=PALETTE, font_scale=0.95,
              rc={"axes.titleweight": "bold", "axes.titlesize": 12, "figure.dpi": 100,
                  "axes.spines.top": False, "axes.spines.right": False})


def pretty(name: str) -> str:
    return name.replace("_", " ").title()


def _fig(size=SIZE):
    fig, ax = plt.subplots(figsize=size)
    return fig, ax


def _empty(title: str):
    fig, ax = _fig()
    ax.text(0.5, 0.5, "No data for the current filters", ha="center", va="center", color="grey")
    ax.set_title(textwrap.fill(title, 46))
    ax.axis("off")
    return fig


def _top_levels(df, cat, n=8, by=None):
    if by is not None:
        order = df.groupby(cat, observed=True)[by].mean().sort_values(ascending=False)
    else:
        order = df[cat].value_counts()
        order = order[order > 0]
    return list(order.head(n).index)


def _sample(df, n=SAMPLE):
    return df.sample(n, random_state=0) if len(df) > n else df


# ---------------------------------------------------------------- 1. pie
def pie_chart(df, cat, value=None, top=6):
    title = f"Share of {pretty(value) if value else 'Records'} by {pretty(cat)}"
    if df.empty:
        return _empty(title)
    s = df.groupby(cat, observed=True)[value].sum() if value else df[cat].value_counts()
    s = s[s > 0].sort_values(ascending=False)
    if s.empty:
        return _empty(title)
    if len(s) > top:
        s = pd.concat([s.head(top), pd.Series({"Other": s.iloc[top:].sum()})])
    fig, ax = _fig()
    ax.pie(s.values, labels=None, autopct=lambda p: f"{p:.1f}%" if p >= 3 else "",
           colors=PALETTE[: len(s)], startangle=90, pctdistance=0.78,
           wedgeprops={"edgecolor": "white", "linewidth": 1.5}, textprops={"color": "white", "fontsize": 9})
    ax.legend(s.index.astype(str), title=pretty(cat), loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    ax.set_title(textwrap.fill(title, 46))
    ax.axis("equal")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 2. histogram
def histogram(df, col, log=False, hue=None):
    title = f"Distribution of {pretty(col)}"
    data = df[[c for c in {col, hue} if c]].dropna()
    if log:
        data = data[data[col] > 0]
    if data.empty:
        return _empty(title)
    fig, ax = _fig()
    sns.histplot(data=data, x=col, bins=40, color=PRIMARY, log_scale=log, kde=True, ax=ax,
                 edgecolor="white")
    ax.set_xlabel(pretty(col) + (" (log scale)" if log else ""))
    ax.set_ylabel("Frequency")
    ax.set_title(textwrap.fill(title, 46))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 3. line
def line_chart(df, date, metric, entity, top=5):
    title = f"{pretty(metric)} over Time (top {top} {pretty(entity)})"
    d = df[[date, metric, entity]].dropna()
    if d.empty:
        return _empty(title)
    keep = _top_levels(d, entity, top, by=metric)
    d = d[d[entity].isin(keep)]
    # monthly mean keeps the chart readable on multi-year data
    d = (d.set_index(date).groupby(entity, observed=True)[metric].resample("MS").mean()
         .reset_index())
    fig, ax = _fig()
    sns.lineplot(data=d, x=date, y=metric, hue=entity, hue_order=keep, palette=PALETTE[: len(keep)],
                 linewidth=2, ax=ax)
    ax.set_xlabel(pretty(date))
    ax.set_ylabel("Monthly mean")
    ax.set_title(textwrap.fill(title, 46))
    ax.legend(title=pretty(entity), frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 4. bar
def bar_chart(df, cat, metric, top=10):
    title = f"Top {top} {pretty(cat)} by Average {pretty(metric)}"
    d = df[[cat, metric]].dropna()
    if d.empty:
        return _empty(title)
    s = d.groupby(cat, observed=True)[metric].mean().sort_values(ascending=False).head(top)
    fig, ax = _fig()
    sns.barplot(x=s.values, y=s.index.astype(str), color=PRIMARY, ax=ax)
    ax.set_xlabel(f"Average {pretty(metric)}")
    ax.set_ylabel(pretty(cat))
    ax.set_title(textwrap.fill(title, 46))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 5. scatter
def scatter_plot(df, x, y, hue=None):
    title = f"{pretty(y)} vs {pretty(x)}"
    cols = [c for c in {x, y, hue} if c]
    d = df[cols].dropna()
    if d.empty:
        return _empty(title)
    d = _sample(d, 5000)
    fig, ax = _fig()
    kw = {}
    if hue:
        levels = _top_levels(d, hue, 8)
        d = d[d[hue].isin(levels)]
        kw = {"hue": hue, "hue_order": levels, "palette": PALETTE[: len(levels)]}
    else:
        kw = {"color": PRIMARY}
    sns.scatterplot(data=d, x=x, y=y, alpha=0.5, s=18, edgecolor=None, ax=ax, **kw)
    ax.set_xlabel(pretty(x))
    ax.set_ylabel(pretty(y))
    ax.set_title(textwrap.fill(title, 46))
    if hue:
        ax.legend(title=pretty(hue), frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 6. box
def box_plot(df, cat, metric, log=False):
    title = f"{pretty(metric)} by {pretty(cat)}"
    d = df[[cat, metric]].dropna()
    if log:
        d = d[d[metric] > 0]
    if d.empty:
        return _empty(title)
    levels = _top_levels(d, cat, 8)
    d = _sample(d[d[cat].isin(levels)])
    fig, ax = _fig()
    sns.boxplot(data=d, x=cat, y=metric, order=levels, hue=cat, hue_order=levels,
                palette=PALETTE[: len(levels)], legend=False, fliersize=2, ax=ax)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel(pretty(cat))
    ax.set_ylabel(pretty(metric) + (" (log)" if log else ""))
    ax.set_title(textwrap.fill(title, 46))
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 7. heatmap
def correlation_heatmap(df, cols):
    title = "Correlation Matrix"
    cols = list(cols)
    if len(cols) < 2 or df.empty:
        return _empty(title)
    corr = df[cols].corr()
    fig, ax = _fig((6.4, 4.8))
    sns.heatmap(corr, annot=len(cols) <= 10, fmt=".2f", cmap=CMAP, vmin=-1, vmax=1, center=0,
                annot_kws={"size": 7}, linewidths=0.5, cbar_kws={"label": "Pearson r"}, ax=ax)
    ax.set_xticklabels([pretty(c) for c in corr.columns], rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels([pretty(c) for c in corr.index], rotation=0, fontsize=8)
    ax.set_title(textwrap.fill(title, 46))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 8. area
def area_chart(df, date, volume, cat, top=6):
    title = f"Cumulative {pretty(volume)} by {pretty(cat)}"
    d = df[[date, volume, cat]].dropna()
    if d.empty:
        return _empty(title)
    keep = _top_levels(d, cat, top)
    d = d[d[cat].isin(keep)]
    pv = (d.groupby([pd.Grouper(key=date, freq="MS"), cat], observed=True)[volume].sum()
          .unstack(cat).fillna(0)[keep].cumsum())
    fig, ax = _fig()
    ax.stackplot(pv.index, pv.T.values, labels=[str(k) for k in keep], colors=PALETTE[: len(keep)], alpha=0.9)
    ax.set_xlabel(pretty(date))
    ax.set_ylabel(f"Cumulative {pretty(volume)}")
    ax.set_title(textwrap.fill(title, 46))
    ax.legend(title=pretty(cat), frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 9. count plot
def count_plot(df, cat, top=10):
    title = f"Number of Records by {pretty(cat)}"
    d = df[[cat]].dropna()
    if d.empty:
        return _empty(title)
    levels = _top_levels(d, cat, top)
    fig, ax = _fig()
    sns.countplot(data=d, y=cat, order=levels, color=PRIMARY, ax=ax)
    ax.set_xlabel("Count")
    ax.set_ylabel(pretty(cat))
    ax.set_title(textwrap.fill(title, 46))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 10. violin
def violin_plot(df, cat, metric, log=False):
    title = f"Density of {pretty(metric)} by {pretty(cat)}"
    d = df[[cat, metric]].dropna()
    if log:
        d = d[d[metric] > 0]
        d[metric] = np.log10(d[metric])
    if d.empty:
        return _empty(title)
    levels = _top_levels(d, cat, 6)
    d = _sample(d[d[cat].isin(levels)], 8000)
    d[cat] = d[cat].astype(str)
    fig, ax = _fig()
    sns.violinplot(data=d, x=cat, y=metric, order=[str(l) for l in levels], hue=cat,
                   hue_order=[str(l) for l in levels], palette=PALETTE[: len(levels)],
                   legend=False, inner="quartile", cut=0, density_norm="width", ax=ax)
    ax.set_xlabel(pretty(cat))
    ax.set_ylabel(pretty(metric) + (" (log10)" if log else ""))
    ax.set_title(textwrap.fill(title, 46))
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- bonus
def pair_plot(df, cols, hue=None):
    cols = list(cols)[:4]
    d = df[cols + ([hue] if hue else [])].dropna()
    if len(d) < 10 or len(cols) < 2:
        return _empty("Pair Plot")
    d = _sample(d, 1500)
    kw = {}
    if hue:
        levels = _top_levels(d, hue, 5)
        d = d[d[hue].isin(levels)].copy()
        d[hue] = d[hue].astype(str)
        kw = {"hue": hue, "palette": PALETTE[: len(levels)]}
    g = sns.pairplot(d, vars=cols, height=1.8, plot_kws={"s": 12, "alpha": 0.5}, corner=True, **kw)
    g.figure.suptitle("Pair Plot", y=1.02, fontweight="bold")
    return g.figure


def bubble_chart(df, x, y, size, hue=None):
    title = f"{pretty(y)} vs {pretty(x)} (bubble = {pretty(size)})"
    cols = [c for c in {x, y, size, hue} if c]
    d = df[cols].dropna()
    if d.empty:
        return _empty(title)
    d = _sample(d, 600)
    fig, ax = _fig()
    kw = {"hue": hue, "palette": PALETTE} if hue else {"color": PRIMARY}
    if hue:
        d = d[d[hue].isin(_top_levels(d, hue, 8))]
    sns.scatterplot(data=d, x=x, y=y, size=size, sizes=(15, 400), alpha=0.5, legend=False, ax=ax, **kw)
    ax.set_xlabel(pretty(x))
    ax.set_ylabel(pretty(y))
    ax.set_title(textwrap.fill(title, 46))
    fig.tight_layout()
    return fig
