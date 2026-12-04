"""
Constituents of the indices shipped with the app (Yahoo symbols).

Their histories are in seed/, a read-only layer read in place by cache_store
(never copied), so they are there even after a restart that empties the cache
(Streamlit Cloud).
Lists as of December 2026; rebuild seed/ with tools/build_seed.py after changes.
"""
SP100 = [
    "AAPL", "ABBV", "ABT", "ACN", "ADBE", "AMAT", "AMD", "AMGN", "AMT", "AMZN",
    "ANET", "AVGO", "AXP", "BA", "BAC", "BKNG", "BLK", "BMY", "BNY", "BRK-B",
    "C", "CAT", "CMCSA", "COF", "COP", "COST", "CRM", "CSCO", "CVS", "CVX",
    "DE", "DELL", "DHR", "DIS", "DUK", "EMR", "FDX", "GD", "GE", "GEV",
    "GILD", "GM", "GOOG", "GOOGL", "GS", "HD", "IBM", "INTC", "INTU", "ISRG",
    "JNJ", "JPM", "KO", "LIN", "LLY", "LMT", "LOW", "LRCX", "MA", "MCD",
    "MDLZ", "MDT", "META", "MMM", "MO", "MRK", "MS", "MSFT", "MU", "NEE",
    "NFLX", "NOW", "NVDA", "ORCL", "PANW", "PEP", "PFE", "PG", "PLTR", "PM",
    "QCOM", "RTX", "SBUX", "SCHW", "SNDK", "SO", "T", "TMO", "TMUS", "TSLA",
    "TXN", "UBER", "UNH", "UNP", "UPS", "USB", "V", "VZ", "WFC", "WMT", "XOM",
]
DAX40 = [
    "ADS.DE", "AIR.DE", "ALV.DE", "BAS.DE", "BAYN.DE", "BEI.DE", "BMW.DE",
    "BNR.DE", "CBK.DE", "CON.DE", "DTG.DE", "DBK.DE", "DB1.DE", "DHL.DE",
    "DTE.DE", "EOAN.DE", "FRE.DE", "FME.DE", "G1A.DE", "HNR1.DE", "HEI.DE",
    "HEN3.DE", "IFX.DE", "MBG.DE", "MRK.DE", "MTX.DE", "MUV2.DE", "HOT.DE",
    "QIA.DE", "RHM.DE", "RWE.DE", "SAP.DE", "G24.DE", "SIE.DE", "ENR.DE",
    "SHL.DE", "SY1.DE", "VOW3.DE", "VNA.DE", "ZAL.DE",
]
FTSEMIB40 = [
    "A2A.MI", "AMP.MI", "AVIO.MI", "AZM.MI", "BGN.MI", "BMED.MI", "BMPS.MI",
    "BAMI.MI", "BPE.MI", "BC.MI", "BZU.MI", "CPR.MI", "ENEL.MI", "ENI.MI",
    "RACE.MI", "FCT.MI", "FBK.MI", "G.MI", "HER.MI", "ISP.MI", "INW.MI",
    "IG.MI", "LDO.MI", "LTMC.MI", "MB.MI", "MONC.MI", "NEXI.MI", "PIRC.MI",
    "PST.MI", "PRY.MI", "SPM.MI", "SRG.MI", "STLAM.MI", "STMMI.MI", "TPRO.MI",
    "TIT.MI", "TEN.MI", "TRN.MI", "UCG.MI", "UNI.MI",
]
INDICES = {"S&P 100": SP100, "DAX 40": DAX40, "FTSE MIB 40": FTSEMIB40}
# exchange rates for the analysis currency (EUR <-> USD)
FX = ["EURUSD=X", "USDEUR=X"]
# risk-free rates (type Risk-free): €STR from the ECB for EUR, ^IRX for USD
RATES = ["ESTR", "^IRX"]


def seed_tickers() -> list:
    out = []
    for tks in list(INDICES.values()) + [FX, RATES]:
        out += [t for t in tks if t not in out]
    return out
