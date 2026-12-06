# 🌍 Global Macro Monitor (Streamlit)

Cross-asset monitor with four pages: **Equity**, **Fixed Income & FX**, **Commodities**,
**Global Macro**.
It only uses free data sources, so no API key is needed.

## Run

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Structure

```
app.py                  # entry point + navigation (st.navigation)
core/config.py          # every ticker / series id: edit here
core/data.py            # all network calls, cached (st.cache_data)
core/analytics.py       # pure maths: performance, FX crosses, synthetic bond TR
core/ui.py              # theme (CSS + Plotly template), charts, top bar
views/equity.py         # indices monitor + top news, TradingView chart, single-stock analysis, heatmaps
views/watchlist_tab.py  # Equity › Watch-list: TradingView chart + watch-lists with categories
core/watchlist.py       # watch-list storage (user_data/watchlists.json) + TradingView → Yahoo mapping
views/fixed_income.py   # govt yields (1Y-10Y) + yield curves by date, CDS indices, RFRs, FX matrix, UST & OAT TR
views/commodity.py      # gold, silver, WTI vs Brent, copper, wheat
views/macro.py          # CPI / core CPI, GDP, PMIs, unemployment (EZ, CN, JP, US, FR), news
```

## Watch-list storage (local and Streamlit Cloud)

Without configuration, watch-lists are saved in `user_data/watchlists.json` (not in git,
so a Streamlit Cloud deployment starts with the example list and loses changes on restart).
To share the same lists between your computer and Streamlit Cloud, store them in a
**secret GitHub Gist**:

1. Create a GitHub token with the **Gists: read and write** permission only
   (Settings › Developer settings › Fine-grained tokens › Account permissions › Gists).
2. Put it in `.streamlit/secrets.toml` (ignored by git):
   ```toml
   [watchlist]
   github_token = "github_pat_..."
   ```
3. Run `python -m core.watchlist create-gist`: it creates the secret gist from your local
   lists and prints its id. Add `gist_id = "..."` under `[watchlist]` in the same file.
4. Copy the `[watchlist]` block into the Streamlit Cloud app's **Settings › Secrets**.

If the gist cannot be reached, the page shows a warning and does not save, so the stored
lists are never overwritten.

## Data sources & methodology

| Block | Source | Note |
|---|---|---|
| Indices, stocks, FX, futures | Yahoo Finance (`yfinance`) | MSCI Brazil uses the EWZ ETF as a proxy |
| Interactive index chart | TradingView Advanced Chart embed widget (free, no key) | symbol map in `config.TV_SYMBOLS` |
| Watch-list (Equity › Watch-list) | TradingView embed for the chart, Yahoo spark quotes for last / change (daily closes for futures) | lists saved locally in `user_data/watchlists.json` (not versioned); symbol search by name or ticker via Yahoo search, mapped to TradingView `EXCHANGE:TICKER` (`core/watchlist.py::yahoo_to_tv`) |
| Market summary (US, Europe, France, China, Japan) | Yahoo index closes + Yahoo news | rule-based comment (streak, 52w high, 50-day MA, VIX); list in `config.MARKET_SUMMARY` |
| "Markets open" ticker tape | trading hours in `config.MARKET_SESSIONS` + Yahoo index quotes | regular sessions Mon–Fri incl. lunch breaks; public holidays not handled |
| World equity map | Yahoo Finance, one benchmark index per country (34 countries) | list in `config.WORLD_MAP_INDICES` |
| Equity news | Yahoo Finance search news (RSS fallback) | cached 15 min |
| Stock picker universe + USD mkt caps | companiesmarketcap.com CSV | 3,000 largest companies; any Yahoo ticker can be typed |
| Company profile, EPS, P/E, mkt cap | Yahoo `Ticker.info` (cached 1h) | 1M vol = annualised std of 21 daily log returns |
| S&P 500 & CAC 40 constituents | Wikipedia (descriptive User-Agent required) | CAC 40 sized by Yahoo market cap |
| Stoxx Europe 600 constituents & weights | Xtrackers STOXX Europe 600 ETF holdings (DWS), ISIN → ticker via Yahoo search | cached 24h (ISIN map 7 days) |
| €STR | ECB Data Portal (FRED fallback) | |
| SOFR, SONIA | FRED | |
| TONAR | Bank of Japan API (FRED/OECD monthly fallback) | |
| Govt yields 1Y–10Y (9 countries) | CNBC quote service (FRED fallback) | config in `config.GOVT_BONDS` |
| Yield curves by date | CNBC chart service: daily ~3 years, weekly ~15 years | UK, Greece, China quoted on few maturities |
| CDS indices (iTraxx Main / Crossover, CDX IG / HY) | proxies: ICE BofA option-adjusted spreads via FRED (Euro HY, US IG, US HY) | real CDS levels are proprietary (S&P Global); FRED keeps ~3 years; no free Euro IG proxy, so iTraxx Main shows n/a; config in `config.CDS_INDICES` |
| UST TR | GOVT/IEF/TLT adjusted close + synthetic 10Y TR from FRED DGS10 | |
| OAT TR | synthetic 10Y TR from OECD monthly yield + live CNBC point | |
| CPI / core CPI | US: BLS via FRED · EZ, FR: Eurostat HICP (`prc_hicp_minr`) · JP, CN: OECD (BIS fallback) | China core CPI: latest print only (Trading Economics) |
| Real GDP growth | OECD quarterly national accounts · EZ: Eurostat | |
| PMIs | forexfactory.com calendar actuals (S&P Global / HCOB, ISM, NBS, RatingDog) | PMIs are proprietary: no free history; Japan services not listed |
| Unemployment | Eurostat (EZ, FR) · OECD (US, JP) · China: Trading Economics | |
| Financial news | Yahoo Finance search (`yf.Search`), topics in `config.NEWS_TOPICS` | Yahoo RSS headline feed as fallback |

**Synthetic total-return index**: each period you buy a 10Y par bond at the previous
yield, reprice it at the new yield with a slightly shorter maturity, and add the coupon
accrued (`core/analytics.py::synthetic_bond_tr_index`). The official Bloomberg and FTSE
TR indices are not free; with a Bloomberg terminal, replace these with
`LUATTRUU Index` / your French govt index.

The unofficial endpoints (CNBC, companiesmarketcap, Yahoo) can change without notice.
Every block fails on its own and shows a warning, so the rest of the page still loads.
