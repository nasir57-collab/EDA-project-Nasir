# COVID-19 Global Data Dashboard

Interactive EDA dashboard built with Python, Pandas, Matplotlib, Seaborn and Streamlit.
Course: Exploratory Data Analysis — Instructor: Ali Hassan Sherazi.

## Dataset
- **Name:** COVID-19 Data (`owid-covid-data.csv`, kept under its original file name in `data/`)
- **Source:** Our World in Data — https://github.com/owid/covid-19-data/tree/master/public/data
- **License:** Creative Commons BY 4.0
- **Size:** 429,435 rows x 67 columns (255 locations, 2020-01-01 to 2024-08-14)
- **Mess handled:** many columns >90% empty, aggregate rows (`OWID_*`: continents/income groups), gaps in cumulative `total_*` series, inconsistent `tests_units` values.

## Install and run
Easiest: double-click `run.bat` (Windows) or run `python run.py` — it installs everything and opens the dashboard.

Manual:
```bash
pip install -r requirements.txt
streamlit run app.py
```
The app loads the first CSV found in `data/` and detects date, numeric and categorical columns automatically, so another dataset can be dropped in (chart-setting dropdowns then choose the columns).

## Project structure
```
data/owid-covid-data.csv   original dataset
notebooks/analysis.ipynb   EDA
app.py                     Streamlit dashboard (layout, filters, KPIs)
charts.py                  all chart functions
filters.py                 loading, cleaning, profiling, filtering
requirements.txt
run.py / run.bat / run.sh     one-click launcher
```

## Features
- **10 required charts:** pie, histogram, line, bar, scatter, box, heatmap, area, count plot, violin. **Bonus:** pair plot, bubble chart.
- **Filters (all linked to every chart and KPI):** date range, category, multi-select, numeric range slider (with option to keep missing values), keyword search, one-click reset.
- KPI cards, data-cleaning report, filtered-data table with CSV download, wide responsive layout.

## Cleaning steps (Pandas)
Strip text and normalise blanks to NaN, parse dates, drop duplicates, remove 34,124 aggregate rows, drop empty columns, set negative daily values to NaN, forward-fill 1.08 million gaps in cumulative `total_*` columns per location, convert low-cardinality text to `category`, downcast floats.

## Main insights
- Daily cases per million are extremely skewed, so log scales are used for distribution charts.
- Across countries, deaths per million correlate more with median age (r = 0.68) than with GDP per capita (r = 0.28).
- Global reported cases peaked in January 2022 (Omicron).
- Testing data ends after 2022 and hospital/ICU columns are filled in only ~9% of rows.
- Peru has the highest deaths per million (about 6,600), then Bulgaria and North Macedonia.

## Demo
Record a 5-10 minute walkthrough: dataset and cleaning report, each chart section, then show filters changing every chart, and the reset button.
