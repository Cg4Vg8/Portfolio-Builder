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
# FTSE 100: the 50 largest constituents by market capitalisation, from the FTSE 100
# constituents as of December 2026 (FTSE Russell quarterly review) ranked by the
# Yahoo Finance market capitalisation on 2026-12-05 (a proxy of the free-float
# adjusted capitalisation used by FTSE Russell). London prices are mostly in pence
# (GBp): fx.MINOR_UNITS converts them (1 GBP = 100 GBp); CPG.L and IHG.L are quoted
# in USD on Yahoo. Ashtead (AHT), Phoenix (PHNX) and DS Smith (SMDS) are no longer
# listed on Yahoo under those symbols and were left out.
FTSE100_TOP50 = [
    "AZN.L", "HSBA.L", "SHEL.L", "RR.L", "ULVR.L", "RIO.L", "BATS.L", "BP.L",
    "GSK.L", "NG.L", "BA.L", "GLEN.L", "REL.L", "BARC.L", "LLOY.L", "LSEG.L",
    "CPG.L", "NWG.L", "DGE.L", "STAN.L", "AAL.L", "RKT.L", "TSCO.L", "SSE.L",
    "HLN.L", "ANTO.L", "EXPN.L", "III.L", "IMB.L", "VOD.L", "PRU.L", "AV.L",
    "BT-A.L", "IHG.L", "IAG.L", "FRES.L", "NXT.L", "CCH.L", "LGEN.L", "SMT.L",
    "HLMA.L", "ABF.L", "SGRO.L", "ADM.L", "INF.L", "UU.L", "SGE.L", "SVT.L",
    "AAF.L", "SN.L",
]
INDICES = {"S&P 100": SP100, "DAX 40": DAX40, "FTSE MIB 40": FTSEMIB40,
           "FTSE 100 (top 50)": FTSE100_TOP50}
# index levels (type Index, not investable)
INDEX_SYMBOLS = ["^FTSE"]
# exchange rates for the analysis currencies. One direction per pair: the inverse
# (e.g. EURGBP = 1 / GBPEUR) and crosses through USD are derived by fx.resolve_rate.
FX = ["EURUSD=X", "GBPUSD=X", "GBPEUR=X", "GBPCHF=X", "GBPJPY=X"]
# risk-free rates (type Risk-free): €STR (ECB) for EUR, ^IRX for USD, SONIA (Bank
# of England) for GBP
RATES = ["ESTR", "^IRX", "SONIA"]


def core_tickers() -> list:
    """The core data shipped in seed/ and always updated: index levels,
    exchange rates, risk-free rates. Single stocks are in the catalog only and
    are downloaded on demand."""
    return INDEX_SYMBOLS + FX + RATES


def catalog_tickers() -> list:
    """Every instrument of the shipped lists (catalog/assets.csv is built from them)."""
    out = []
    for tks in list(INDICES.values()) + [core_tickers()]:
        out += [t for t in tks if t not in out]
    return out


def membership(ticker: str) -> str:
    """The shipped indices the ticker belongs to ("" for none)."""
    return ", ".join(name for name, tks in INDICES.items() if ticker in tks)
