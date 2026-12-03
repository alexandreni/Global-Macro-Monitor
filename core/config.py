"""Static configuration: tickers, labels and data-source identifiers."""

# --------------------------------------------------------------------------
# EQUITY
# --------------------------------------------------------------------------
REGION_ORDER = ["Americas", "Europe", "Asia-Pacific"]

# (region, index name, Bloomberg ticker, Yahoo ticker, currency, country)
EQUITY_INDICES = [
    ("Americas", "S&P 500", "SPX Index", "^GSPC", "USD", "United States"),
    ("Americas", "Nasdaq 100", "NDX Index", "^NDX", "USD", "United States"),
    ("Americas", "MSCI Brazil*", "MXBR Index", "EWZ", "USD", "Brazil"),
    ("Europe", "Euro Stoxx 50", "SX5E Index", "^STOXX50E", "EUR", "Eurozone"),
    ("Europe", "Stoxx Europe 600", "SXXP Index", "^STOXX", "EUR", "Europe"),
    ("Europe", "CAC 40", "CAC Index", "^FCHI", "EUR", "France"),
    ("Europe", "DAX", "DAX Index", "^GDAXI", "EUR", "Germany"),
    ("Europe", "IBEX 35", "IBEX Index", "^IBEX", "EUR", "Spain"),
    ("Europe", "FTSE MIB", "FTSEMIB Index", "FTSEMIB.MI", "EUR", "Italy"),
    ("Europe", "SMI", "SMI Index", "^SSMI", "CHF", "Switzerland"),
    ("Europe", "FTSE 100", "UKX Index", "^FTSE", "GBP", "United Kingdom"),
    ("Asia-Pacific", "Hang Seng", "HSI Index", "^HSI", "HKD", "Hong Kong"),
    ("Asia-Pacific", "Nikkei 225", "NKY Index", "^N225", "JPY", "Japan"),
    ("Asia-Pacific", "SSE Composite", "SHCOMP Index", "000001.SS", "CNY", "China"),
    ("Asia-Pacific", "TAIEX", "TWSE Index", "^TWII", "TWD", "Taiwan"),
    ("Asia-Pacific", "KOSPI", "KOSPI Index", "^KS11", "KRW", "South Korea"),
    ("Asia-Pacific", "Sensex", "SENSEX Index", "^BSESN", "INR", "India"),
]
# World equity map: (ISO-3, country, benchmark index, Yahoo ticker).
# Countries already in EQUITY_INDICES reuse that index; the others are map-only.
# Only tickers with a full daily history on Yahoo are kept (Poland, Saudi Arabia,
# Thailand, Philippines, Egypt, Argentina, Chile... return no usable series).
WORLD_MAP_INDICES = [
    ("USA", "United States", "S&P 500", "^GSPC"),
    ("CAN", "Canada", "S&P/TSX Composite", "^GSPTSE"),
    ("MEX", "Mexico", "S&P/BMV IPC", "^MXX"),
    ("BRA", "Brazil", "MSCI Brazil (EWZ, USD)", "EWZ"),
    ("GBR", "United Kingdom", "FTSE 100", "^FTSE"),
    ("FRA", "France", "CAC 40", "^FCHI"),
    ("DEU", "Germany", "DAX", "^GDAXI"),
    ("ESP", "Spain", "IBEX 35", "^IBEX"),
    ("ITA", "Italy", "FTSE MIB", "FTSEMIB.MI"),
    ("CHE", "Switzerland", "SMI", "^SSMI"),
    ("NLD", "Netherlands", "AEX", "^AEX"),
    ("BEL", "Belgium", "BEL 20", "^BFX"),
    ("PRT", "Portugal", "PSI", "PSI20.LS"),
    ("AUT", "Austria", "ATX", "^ATX"),
    ("IRL", "Ireland", "ISEQ All-Share", "^ISEQ"),
    ("SWE", "Sweden", "OMX Stockholm 30", "^OMX"),
    ("NOR", "Norway", "Oslo Børs Benchmark", "OSEBX.OL"),
    ("DNK", "Denmark", "OMX Copenhagen 25", "^OMXC25"),
    ("FIN", "Finland", "OMX Helsinki 25", "^OMXH25"),
    ("GRC", "Greece", "Athens General", "GD.AT"),
    ("TUR", "Turkey", "BIST 100", "XU100.IS"),
    ("ISR", "Israel", "TA-125", "^TA125.TA"),
    ("ZAF", "South Africa", "FTSE/JSE Top 40", "^J203.JO"),
    ("IND", "India", "Sensex", "^BSESN"),
    ("CHN", "China", "SSE Composite", "000001.SS"),
    ("HKG", "Hong Kong", "Hang Seng", "^HSI"),
    ("TWN", "Taiwan", "TAIEX", "^TWII"),
    ("KOR", "South Korea", "KOSPI", "^KS11"),
    ("JPN", "Japan", "Nikkei 225", "^N225"),
    ("IDN", "Indonesia", "Jakarta Composite", "^JKSE"),
    ("SGP", "Singapore", "Straits Times", "^STI"),
    ("MYS", "Malaysia", "FTSE Bursa Malaysia KLCI", "^KLSE"),
    ("AUS", "Australia", "S&P/ASX 200", "^AXJO"),
    ("NZL", "New Zealand", "S&P/NZX 50", "^NZ50"),
]

# Market summary cards at the top of the Equity page:
# (region, (main index, Yahoo), (secondary, Yahoo) or None, Yahoo news queries)
# CSI 300 and TOPIX have no usable daily series on Yahoo: Hang Seng and the TOPIX ETF
# (1306.T) are used as secondary gauges instead.
MARKET_SUMMARY = [
    ("United States", ("S&P 500", "^GSPC"), ("Nasdaq 100", "^NDX"),
     ("Wall Street stocks", "S&P 500")),
    ("Europe", ("Stoxx Europe 600", "^STOXX"), ("Euro Stoxx 50", "^STOXX50E"),
     ("European stocks", "Stoxx 600")),
    ("France", ("CAC 40", "^FCHI"), None, ("CAC 40", "Paris stocks")),
    ("China", ("SSE Composite", "000001.SS"), ("Hang Seng", "^HSI"),
     ("China stocks", "Shanghai Composite")),
    ("Japan", ("Nikkei 225", "^N225"), ("TOPIX ETF (1306.T)", "1306.T"),
     ("Nikkei", "Japan stocks")),
]
VIX_TICKER = "^VIX"

# Regular trading sessions (local time, Mon-Fri; public holidays not handled), used by
# the "markets open now" ticker tape. (exchange, city, IANA tz, sessions, index, Yahoo)
MARKET_SESSIONS = [
    ("NZX", "Wellington", "Pacific/Auckland", [("10:00", "16:45")], "S&P/NZX 50", "^NZ50"),
    ("ASX", "Sydney", "Australia/Sydney", [("10:00", "16:00")], "S&P/ASX 200", "^AXJO"),
    ("TSE", "Tokyo", "Asia/Tokyo", [("09:00", "11:30"), ("12:30", "15:30")], "Nikkei 225", "^N225"),
    ("KRX", "Seoul", "Asia/Seoul", [("09:00", "15:30")], "KOSPI", "^KS11"),
    ("TWSE", "Taipei", "Asia/Taipei", [("09:00", "13:30")], "TAIEX", "^TWII"),
    ("SSE", "Shanghai", "Asia/Shanghai", [("09:30", "11:30"), ("13:00", "15:00")],
     "SSE Composite", "000001.SS"),
    ("HKEX", "Hong Kong", "Asia/Hong_Kong", [("09:30", "12:00"), ("13:00", "16:00")],
     "Hang Seng", "^HSI"),
    ("SGX", "Singapore", "Asia/Singapore", [("09:00", "12:00"), ("13:00", "17:00")],
     "Straits Times", "^STI"),
    ("Bursa", "Kuala Lumpur", "Asia/Kuala_Lumpur", [("09:00", "12:30"), ("14:30", "17:00")],
     "FTSE Bursa Malaysia KLCI", "^KLSE"),
    ("IDX", "Jakarta", "Asia/Jakarta", [("09:00", "12:00"), ("13:30", "15:50")],
     "Jakarta Composite", "^JKSE"),
    ("BSE", "Mumbai", "Asia/Kolkata", [("09:15", "15:30")], "Sensex", "^BSESN"),
    ("Borsa Istanbul", "Istanbul", "Europe/Istanbul", [("10:00", "18:00")], "BIST 100", "XU100.IS"),
    ("Athens SE", "Athens", "Europe/Athens", [("10:00", "17:20")], "Athens General", "GD.AT"),
    ("Nasdaq Helsinki", "Helsinki", "Europe/Helsinki", [("10:00", "18:30")],
     "OMX Helsinki 25", "^OMXH25"),
    ("JSE", "Johannesburg", "Africa/Johannesburg", [("09:00", "17:00")],
     "FTSE/JSE Top 40", "^J203.JO"),
    ("Euronext Paris", "Paris", "Europe/Paris", [("09:00", "17:30")], "CAC 40", "^FCHI"),
    ("Xetra", "Frankfurt", "Europe/Berlin", [("09:00", "17:30")], "DAX", "^GDAXI"),
    ("Euronext Amsterdam", "Amsterdam", "Europe/Amsterdam", [("09:00", "17:30")], "AEX", "^AEX"),
    ("Euronext Brussels", "Brussels", "Europe/Brussels", [("09:00", "17:30")], "BEL 20", "^BFX"),
    ("BME", "Madrid", "Europe/Madrid", [("09:00", "17:30")], "IBEX 35", "^IBEX"),
    ("Borsa Italiana", "Milan", "Europe/Rome", [("09:00", "17:30")], "FTSE MIB", "FTSEMIB.MI"),
    ("SIX", "Zurich", "Europe/Zurich", [("09:00", "17:30")], "SMI", "^SSMI"),
    ("Wiener Börse", "Vienna", "Europe/Vienna", [("09:00", "17:30")], "ATX", "^ATX"),
    ("Nasdaq Stockholm", "Stockholm", "Europe/Stockholm", [("09:00", "17:30")],
     "OMX Stockholm 30", "^OMX"),
    ("Nasdaq Copenhagen", "Copenhagen", "Europe/Copenhagen", [("09:00", "17:00")],
     "OMX Copenhagen 25", "^OMXC25"),
    ("Oslo Børs", "Oslo", "Europe/Oslo", [("09:00", "16:20")], "Oslo Børs Benchmark", "OSEBX.OL"),
    ("LSE", "London", "Europe/London", [("08:00", "16:30")], "FTSE 100", "^FTSE"),
    ("Euronext Dublin", "Dublin", "Europe/Dublin", [("08:00", "16:30")], "ISEQ All-Share", "^ISEQ"),
    ("Euronext Lisbon", "Lisbon", "Europe/Lisbon", [("08:00", "16:30")], "PSI", "PSI20.LS"),
    ("B3", "São Paulo", "America/Sao_Paulo", [("10:00", "17:00")], "Ibovespa", "^BVSP"),
    ("NYSE / Nasdaq", "New York", "America/New_York", [("09:30", "16:00")], "S&P 500", "^GSPC"),
    ("TSX", "Toronto", "America/Toronto", [("09:30", "16:00")], "S&P/TSX Composite", "^GSPTSE"),
    ("BMV", "Mexico City", "America/Mexico_City", [("08:30", "15:00")], "S&P/BMV IPC", "^MXX"),
]

# Yahoo ticker -> TradingView symbol (TVC = TradingView's own feed, free in embeds)
TV_SYMBOLS = {
    "^GSPC": "TVC:SPX", "^NDX": "NASDAQ:NDX", "EWZ": "AMEX:EWZ",
    "^STOXX50E": "TVC:SX5E", "^STOXX": "TVC:SXXP", "^FCHI": "TVC:CAC40",
    "^GDAXI": "TVC:DEU40", "^IBEX": "TVC:IBEX35", "FTSEMIB.MI": "INDEX:FTSEMIB",
    "^SSMI": "TVC:SSMI", "^FTSE": "TVC:UKX", "^HSI": "TVC:HSI", "^N225": "TVC:NI225",
    "000001.SS": "SSE:000001", "^TWII": "INDEX:TAIEX", "^KS11": "TVC:KOSPI",
    "^BSESN": "BSE:SENSEX",
}
# TradingView Advanced Chart widget options
TV_INTERVALS = {"1 min": "1", "5 min": "5", "15 min": "15", "1 hour": "60",
                "4 hours": "240", "Daily": "D", "Weekly": "W", "Monthly": "M"}
TV_STYLES = {"Candles": "1", "Bars": "0", "Line": "2", "Area": "3",
             "Heikin Ashi": "8", "Hollow candles": "9", "Baseline": "10"}
TV_STUDIES = {"SMA": "STD;SMA", "EMA": "STD;EMA", "Bollinger Bands": "STD;Bollinger_Bands",
              "RSI": "STD;RSI", "MACD": "STD;MACD", "Stochastic": "STD;Stochastic",
              "VWAP": "STD;VWAP", "Volume": "STD;Volume"}

PROXY_NOTE = (
    "*MSCI Brazil: Yahoo Finance does not publish the MSCI index level, "
    "so the iShares MSCI Brazil ETF (EWZ, USD) is used as a tracker."
)

# Chart windows -> (yfinance period, interval)
WINDOWS = {
    "1D": ("5d", "5m"),     # sliced to the last session
    "1W": ("5d", "15m"),
    "1M": ("1mo", "1h"),
    "6M": ("6mo", "1d"),
    "1Y": ("1y", "1d"),
    "10Y": ("10y", "1wk"),
}

# EURO STOXX 50 composition (hard-coded; review after each September review)
# (Yahoo ticker, name, GICS sector)
SX5E_CONSTITUENTS = [
    ("ADS.DE", "Adidas", "Consumer Discretionary"),
    ("ADYEN.AS", "Adyen", "Financials"),
    ("AD.AS", "Ahold Delhaize", "Consumer Staples"),
    ("AI.PA", "Air Liquide", "Materials"),
    ("AIR.PA", "Airbus", "Industrials"),
    ("ALV.DE", "Allianz", "Financials"),
    ("ABI.BR", "AB InBev", "Consumer Staples"),
    ("ARGX.BR", "argenx", "Health Care"),
    ("ASML.AS", "ASML", "Information Technology"),
    ("CS.PA", "AXA", "Financials"),
    ("BAS.DE", "BASF", "Materials"),
    ("BAYN.DE", "Bayer", "Health Care"),
    ("BBVA.MC", "BBVA", "Financials"),
    ("SAN.MC", "Banco Santander", "Financials"),
    ("BMW.DE", "BMW", "Consumer Discretionary"),
    ("BNP.PA", "BNP Paribas", "Financials"),
    ("BN.PA", "Danone", "Consumer Staples"),
    ("DB1.DE", "Deutsche Börse", "Financials"),
    ("DHL.DE", "DHL Group", "Industrials"),
    ("DTE.DE", "Deutsche Telekom", "Communication Services"),
    ("ENEL.MI", "Enel", "Utilities"),
    ("ENI.MI", "Eni", "Energy"),
    ("EL.PA", "EssilorLuxottica", "Health Care"),
    ("RACE.MI", "Ferrari", "Consumer Discretionary"),
    ("RMS.PA", "Hermès", "Consumer Discretionary"),
    ("IBE.MC", "Iberdrola", "Utilities"),
    ("ITX.MC", "Inditex", "Consumer Discretionary"),
    ("IFX.DE", "Infineon", "Information Technology"),
    ("INGA.AS", "ING", "Financials"),
    ("ISP.MI", "Intesa Sanpaolo", "Financials"),
    ("OR.PA", "L'Oréal", "Consumer Staples"),
    ("MC.PA", "LVMH", "Consumer Discretionary"),
    ("MBG.DE", "Mercedes-Benz", "Consumer Discretionary"),
    ("MUV2.DE", "Munich Re", "Financials"),
    ("NDA-FI.HE", "Nordea", "Financials"),
    ("PRX.AS", "Prosus", "Consumer Discretionary"),
    ("RHM.DE", "Rheinmetall", "Industrials"),
    ("SAF.PA", "Safran", "Industrials"),
    ("SGO.PA", "Saint-Gobain", "Industrials"),
    ("SAN.PA", "Sanofi", "Health Care"),
    ("SAP.DE", "SAP", "Information Technology"),
    ("SU.PA", "Schneider Electric", "Industrials"),
    ("SIE.DE", "Siemens", "Industrials"),
    ("ENR.DE", "Siemens Energy", "Industrials"),
    ("STLAM.MI", "Stellantis", "Consumer Discretionary"),
    ("TTE.PA", "TotalEnergies", "Energy"),
    ("UCG.MI", "UniCredit", "Financials"),
    ("DG.PA", "Vinci", "Industrials"),
    ("VOW3.DE", "Volkswagen", "Consumer Discretionary"),
    ("DBK.DE", "Deutsche Bank", "Financials"),
]

# Fallback universe if companiesmarketcap.com cannot be reached
FALLBACK_MEGACAPS = [
    "NVDA", "MSFT", "AAPL", "GOOGL", "AMZN", "META", "AVGO", "TSM", "BRK-B",
    "TSLA", "2222.SR", "JPM", "WMT", "LLY", "V", "ORCL", "MA", "XOM", "NFLX",
    "COST", "JNJ", "PG", "HD", "ABBV", "BAC", "005930.KS", "0700.HK", "ASML",
    "SAP", "KO", "UNH", "PLTR", "AMD", "CVX", "GE", "CSCO", "WFC", "PM",
    "IBM", "MS", "1398.HK", "NVO", "ROG.SW", "NESN.SW", "MC.PA", "AZN",
    "TM", "HSBC", "SHEL", "RMS.PA", "OR.PA", "LIN", "MCD", "CRM", "BABA",
    "RELIANCE.NS", "HDFCBANK.NS", "600519.SS", "NOVN.SW", "SIE.DE",
]

# --------------------------------------------------------------------------
# FIXED INCOME
# --------------------------------------------------------------------------
# Overnight risk-free rates
OVERNIGHT_RATES = [
    # (currency, name, administrator)
    ("EUR", "€STR", "ECB"),
    ("USD", "SOFR", "NY Fed"),
    ("GBP", "SONIA", "Bank of England"),
    ("JPY", "TONAR", "Bank of Japan"),
    ("CHF", "SARON", "SIX"),
]

# Term rates under the overnight table. Term SOFR (CME) is licensed with no free feed:
# proxied by the US Treasury bill constant-maturity yields of the same tenor (FRED).
TERM_SOFR_PROXY = {"1M": "DGS1MO", "3M": "DGS3MO", "6M": "DGS6MO", "12M": "DGS1"}

# CMS / swap-rate term structure. No free EUR or USD swap feed exists (FRED's ICE swap
# series stopped in 2016), so: EUR = ECB AAA euro-area government par yield curve,
# USD = US Treasury constant-maturity (par) yields; 12Y interpolated from 10Y and 20Y.
CMS_TENORS = ["1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "12Y"]
USD_CMT = {"1Y": "DGS1", "2Y": "DGS2", "3Y": "DGS3", "5Y": "DGS5", "7Y": "DGS7",
           "10Y": "DGS10", "20Y": "DGS20"}

# Government bond yields (CNBC quote + chart services; FRED fallbacks).
# (country, CNBC prefix, CNBC suffix, Bloomberg generic pattern, {tenor: FRED fallback id})
# CNBC symbol = prefix + tenor + suffix, e.g. "FR" + "10Y" + "-FR" -> FR10Y-FR, US10Y.
# Bloomberg generics are indicative ("{n}" = years); FRED: US daily, others OECD monthly 10Y.
GOVT_BONDS = [
    ("United States", "US", "", "USGG{n}YR Index",
     {"3M": "DGS3MO", "6M": "DGS6MO", "1Y": "DGS1", "2Y": "DGS2", "5Y": "DGS5",
      "10Y": "DGS10", "30Y": "DGS30"}),
    ("Germany", "DE", "-DE", "GDBR{n} Index", {"10Y": "IRLTLT01DEM156N"}),
    ("France", "FR", "-FR", "GFRN{n} Index", {"10Y": "IRLTLT01FRM156N"}),
    ("Italy", "IT", "-IT", "GBTPGR{n} Index", {"10Y": "IRLTLT01ITM156N"}),
    ("Spain", "ES", "-ES", "GSPG{n}YR Index", {"10Y": "IRLTLT01ESM156N"}),
    ("Greece", "GR", "-GR", "GGGB{n}YR Index", {"10Y": "IRLTLT01GRM156N"}),
    ("United Kingdom", "UK", "-GB", "GUKG{n} Index", {"10Y": "IRLTLT01GBM156N"}),
    ("Japan", "JP", "-JP", "GJGB{n} Index", {"10Y": "IRLTLT01JPM156N"}),
    ("China", "CN", "-CN", "GCNY{n}YR Index", {}),
]
GOVT_TABLE_TENORS = ["3M", "6M", "1Y", "2Y", "5Y", "10Y", "30Y"]
# Curve tenors (label -> years). Not every country is quoted on every tenor.
CURVE_TENORS = {"1M": 1 / 12, "3M": 0.25, "6M": 0.5, "1Y": 1, "2Y": 2, "3Y": 3, "5Y": 5,
                "7Y": 7, "10Y": 10, "15Y": 15, "20Y": 20, "30Y": 30}
CURVE_COUNTRIES = ["France", "Germany", "United Kingdom", "Italy", "Spain", "Greece",
                   "China", "United States"]

# CDS indices. Index levels are proprietary (S&P Global / Markit) with no free feed,
# so each one is tracked by the closest free cash-bond spread: ICE BofA option-adjusted
# spreads from FRED (%, daily, ~3 years of history). None = no free proxy.
# (name, Bloomberg generic, region, proxy label, FRED series id)
CDS_INDICES = [
    ("iTraxx Europe Main", "ITRXEBE", "Europe IG", "No free Euro IG spread", None),
    ("iTraxx Europe Crossover", "ITRXEXE", "Europe HY",
     "ICE BofA Euro High Yield OAS", "BAMLHE00EHYIOAS"),
    ("Markit CDX NA IG", "IBOXUMAE", "US IG", "ICE BofA US Corporate (IG) OAS", "BAMLC0A0CM"),
    ("Markit CDX NA HY", "IBOXHYSE", "US HY", "ICE BofA US High Yield OAS", "BAMLH0A0HYM2"),
]


def cnbc_bond_symbol(prefix: str, suffix: str, tenor: str) -> str:
    return f"{prefix}{tenor}{suffix}"

# FX matrix: Yahoo ticker giving the USD value of 1 unit of the currency
# ("EURUSD=X" = USD per EUR, "JPY=X" = JPY per USD -> inverted)
FX_CCYS = ["EUR", "USD", "GBP", "JPY", "CNY", "MXN", "NOK", "CHF"]
FX_YAHOO = {
    "EUR": ("EURUSD=X", False),
    "GBP": ("GBPUSD=X", False),
    "JPY": ("JPY=X", True),
    "CNY": ("CNY=X", True),
    "MXN": ("MXN=X", True),
    "NOK": ("NOK=X", True),
    "CHF": ("CHF=X", True),
}

# Bond total-return performance table: (group, segment, Yahoo ticker, ccy, proxy label).
# Official Bloomberg / ICE / FTSE bond indices are not freely distributed, so each segment
# is tracked by a liquid ETF; Yahoo's dividend-adjusted close = total return.
BOND_PERF = [
    ("Government", "US Treasuries · medium term", "IEF", "USD",
     "iShares 7-10Y Treasury (IEF)"),
    ("Government", "US Treasuries · long term", "TLT", "USD",
     "iShares 20+Y Treasury (TLT)"),
    ("Government", "Euro govt · medium term", "IBGM.AS", "EUR",
     "iShares € Govt Bond 7-10yr (IBGM)"),
    ("Government", "Euro govt · long term", "IBGL.AS", "EUR",
     "iShares € Govt Bond 15-30yr (IBGL)"),
    ("Credit", "US investment grade", "LQD", "USD", "iShares iBoxx $ IG Corporate (LQD)"),
    ("Credit", "US high yield", "HYG", "USD", "iShares iBoxx $ High Yield Corporate (HYG)"),
    ("Credit", "Euro investment grade", "IEAC.AS", "EUR", "iShares Core € Corp Bond (IEAC)"),
    ("Credit", "Euro high yield", "EUNW.DE", "EUR", "iShares € High Yield Corp Bond (IHYG)"),
]
BOND_PERF_HORIZONS = {"1Y": 1, "3Y": 3, "5Y": 5, "10Y": 10, "20Y": 20}

# Treasury total-return proxies
US_TREASURY_ETFS = {
    "GOVT – iShares US Treasury (all maturities)": "GOVT",
    "IEF – iShares 7-10Y Treasury": "IEF",
    "TLT – iShares 20+Y Treasury": "TLT",
}

# --------------------------------------------------------------------------
# GLOBAL MACRO
# --------------------------------------------------------------------------
MACRO_ECONOMIES = ["Eurozone", "China", "Japan", "United States", "France"]
MACRO_FLAGS = {"Eurozone": "🇪🇺", "China": "🇨🇳", "Japan": "🇯🇵",
               "United States": "🇺🇸", "France": "🇫🇷"}
# Euro-area codes tried in this order on Eurostat ("EA" = evolving composition;
# EA21 since Bulgaria joined on 1 Jan 2026). The series with the latest data wins.
EUROSTAT_EA_GEOS = ("EA", "EA21", "EA20")
OECD_ISO3 = {"China": "CHN", "Japan": "JPN", "United States": "USA", "France": "FRA"}
IMF_CODES = {"Eurozone": "EURO", "China": "CHN", "Japan": "JPN",
             "United States": "USA", "France": "FRA"}
# IMF World Economic Outlook indicators: label -> (code, unit, scale divisor)
IMF_GDP_MEASURES = {
    "Nominal GDP (USD tn)": ("NGDPD", "USD tn", 1_000),
    "GDP at PPP (intl. $ tn)": ("PPPGDP", "intl. $ tn", 1_000),
    "GDP per capita (USD k)": ("NGDPDPC", "USD k", 1_000),
}

# PMI surveys: (economy, survey, ForexFactory event names – flash and/or final)
PMI_SURVEYS = [
    ("Eurozone", "HCOB Manufacturing", ("EZ Flash Manufacturing PMI", "EZ Final Manufacturing PMI")),
    ("Eurozone", "HCOB Services", ("EZ Flash Services PMI", "EZ Final Services PMI")),
    ("China", "NBS Manufacturing (official)", ("CH Manufacturing PMI",)),
    ("China", "NBS Non-Manufacturing (official)", ("CH Non-Manufacturing PMI",)),
    ("China", "RatingDog Manufacturing (ex-Caixin)",
     ("CH RatingDog Manufacturing PMI", "CH Caixin Manufacturing PMI")),
    ("China", "RatingDog Services (ex-Caixin)",
     ("CH RatingDog Services PMI", "CH Caixin Services PMI")),
    ("Japan", "S&P Global Manufacturing", ("JN Flash Manufacturing PMI", "JN Final Manufacturing PMI")),
    ("Japan", "S&P Global Services", ("JN Flash Services PMI", "JN Final Services PMI")),
    ("United States", "S&P Global Manufacturing",
     ("US Flash Manufacturing PMI", "US Final Manufacturing PMI")),
    ("United States", "S&P Global Services", ("US Flash Services PMI", "US Final Services PMI")),
    ("United States", "ISM Manufacturing", ("US ISM Manufacturing PMI",)),
    ("United States", "ISM Services", ("US ISM Services PMI",)),
    ("France", "HCOB Manufacturing", ("FR Flash Manufacturing PMI", "FR Final Manufacturing PMI")),
    ("France", "HCOB Services", ("FR Flash Services PMI", "FR Final Services PMI")),
]

# Financial news (Yahoo Finance): topic -> (search queries, RSS fallback symbols)
NEWS_TOPICS = {
    "Top stories": (("stock market", "global markets", "economy", "Federal Reserve",
                     "ECB", "bond yields", "oil prices"),
                    ("^GSPC", "^STOXX50E", "^N225", "000001.SS", "^FCHI")),
    "Central banks": (("Federal Reserve", "ECB", "Bank of Japan", "PBOC", "interest rates"),
                      ("^TNX", "EURUSD=X", "JPY=X")),
    "Macro data": (("inflation", "GDP growth", "jobs report", "PMI", "recession"),
                   ("^GSPC", "^STOXX50E")),
    "Eurozone": (("eurozone economy", "ECB", "European stocks"), ("^STOXX50E", "^GDAXI")),
    "China": (("China economy", "PBOC", "China stocks"), ("000001.SS", "^HSI")),
    "Japan": (("Japan economy", "Bank of Japan", "Nikkei"), ("^N225", "JPY=X")),
    "United States": (("US economy", "Federal Reserve", "Wall Street"), ("^GSPC", "^NDX")),
    "France": (("France economy", "CAC 40", "French bonds"), ("^FCHI",)),
}

# --------------------------------------------------------------------------
# COMMODITIES (Yahoo front-month continuous futures)
# --------------------------------------------------------------------------
# group -> [(name, Yahoo ticker, unit, exchange)]
COMMODITY_GROUPS = {
    "Precious metals": [
        ("Gold", "GC=F", "USD/oz", "COMEX"),
        ("Silver", "SI=F", "USD/oz", "COMEX"),
        ("Platinum", "PL=F", "USD/oz", "NYMEX"),
        ("Palladium", "PA=F", "USD/oz", "NYMEX"),
    ],
    "Energy": [
        ("WTI crude", "CL=F", "USD/bbl", "NYMEX"),
        ("Brent crude", "BZ=F", "USD/bbl", "ICE"),
        ("Heating oil", "HO=F", "USD/gal", "NYMEX"),
        ("RBOB gasoline", "RB=F", "USD/gal", "NYMEX"),
        ("Nat. gas Henry Hub", "NG=F", "USD/MMBtu", "NYMEX"),
        ("Nat. gas Dutch TTF", "TTF=F", "EUR/MWh", "ICE Endex"),
    ],
    "Industrial metals": [
        ("Copper", "HG=F", "USD/lb", "COMEX"),
        ("Aluminium", "ALI=F", "USD/t", "COMEX"),
        ("Iron ore 62% Fe", "TIO=F", "USD/t", "SGX/COMEX"),
        ("Base metals basket", "DBB", "USD (ETF)", "Invesco DBB"),
        ("Copper miners", "COPX", "USD (ETF)", "Global X COPX"),
    ],
    "Soft commodities": [
        ("Wheat", "ZW=F", "USc/bu", "CBOT"),
        ("Corn", "ZC=F", "USc/bu", "CBOT"),
        ("Soybeans", "ZS=F", "USc/bu", "CBOT"),
        ("Coffee (Arabica)", "KC=F", "USc/lb", "ICE"),
        ("Cocoa", "CC=F", "USD/t", "ICE"),
        ("Sugar #11", "SB=F", "USc/lb", "ICE"),
        ("Cotton", "CT=F", "USc/lb", "ICE"),
        ("Orange juice", "OJ=F", "USc/lb", "ICE"),
    ],
}
# European day-ahead power (Energy-Charts bidding zones)
POWER_ZONES = {"Germany": "DE-LU", "France": "FR", "Spain": "ES"}
