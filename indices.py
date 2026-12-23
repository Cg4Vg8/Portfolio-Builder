"""
Constituents of the indices shipped with the app (Yahoo symbols).

Only core histories are shipped in seed/; the equity lists are catalog metadata.
Lists as of December 2026. Individual equities are downloaded on demand.
"""
import dataclasses
from dataclasses import dataclass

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
# FTSE 100 full membership effective 1 October 2026; December review effective 21 December.
# Yahoo symbol mapping and new metadata require provider verification before release.
FTSE100 = [
    "AZN.L", "HSBA.L", "SHEL.L", "RR.L", "ULVR.L", "RIO.L", "BATS.L", "BP.L",
    "GSK.L", "NG.L", "BA.L", "GLEN.L", "REL.L", "BARC.L", "LLOY.L", "LSEG.L",
    "CPG.L", "NWG.L", "DGE.L", "STAN.L", "AAL.L", "RKT.L", "TSCO.L", "SSE.L",
    "HLN.L", "ANTO.L", "EXPN.L", "III.L", "IMB.L", "VOD.L", "PRU.L", "AV.L",
    "BT-A.L", "IHG.L", "IAG.L", "FRES.L", "NXT.L", "CCH.L", "LGEN.L", "SMT.L",
    "HLMA.L", "ABF.L", "SGRO.L", "ADM.L", "INF.L", "UU.L", "SGE.L", "SVT.L",
    "AAF.L", "SN.L",
    'ABDN.L', 'ALW.L', 'AUTO.L', 'BAB.L', 'BBY.L', 'BTRW.L', 'BLND.L',
    'BNZL.L', 'BRBY.L', 'CNA.L', 'CCEP.L', 'CCC.L', 'CTEC.L', 'CRDA.L',
    'DCC.L', 'DPLM.L', 'EZJ.L', 'EDV.L', 'FCIT.L', 'GAW.L', 'HSX.L',
    'HWDN.L', 'ICG.L', 'IGG.L', 'IMI.L', 'ITRK.L', 'INVP.L', 'ITH.L',
    'JD.L', 'BGEO.L', 'KGF.L', 'LAND.L', 'LMP.L', 'MNG.L', 'MKS.L',
    'MRO.L', 'MTLN.L', 'PSON.L', 'PSH.L', 'PCT.L', 'RTO.L', 'SBRY.L',
    'SMIN.L', 'SPX.L', 'SDLF.L', 'STJ.L', 'BBOX.L', 'WEIR.L', 'WTB.L',
    'WPP.L',
]
# --- the index registry ------------------------------------------------------------------
# One entry per shipped index, under a stable id (settings, saved portfolios and
# backups store the id, never a position or a display name). Everything else in
# this module (INDICES, LOCAL_BENCHMARKS, BENCHMARK_MARKETS, core_tickers) is
# derived from it. To add an index: add its constituents and one IndexDef.


@dataclass(frozen=True)
class IndexDef:
    id: str                       # stable key: never renamed
    name: str                     # display name (may change: aliases keep old ones)
    constituents: tuple
    region: str
    benchmark: str                # default local CAPM benchmark (tradable proxy)
    benchmark_name: str
    benchmark_currency: str
    exposure: str                 # geography of the benchmark's exposure (not its domicile)
    policy: str = ""              # distribution policy, only as stated in the fund's name
    alternative: str = ""         # the index level on Yahoo (price index, not used for beta)
    aliases: tuple = ()           # earlier display names
    core: bool = True             # benchmark history shipped in seed/ and updated


@dataclass(frozen=True)
class BenchmarkDef:
    ticker: str
    name: str
    currency: str
    exposure: str
    policy: str = ""


# What the registry states about a benchmark listing, and on what basis:
#   exchange  from the Yahoo symbol suffix (.DE Xetra, .MI Borsa Italiana);
#   currency  the trading currency of that listing;
#   exposure  the geography of the index the fund tracks (shown in the Country
#             column for these ETFs; it is NOT the fund's domicile, which the
#             app does not record);
#   policy    "Accumulating" only when the fund's own name says "(Acc)";
#             otherwise not stated. Betas use Adjusted Close (dividends
#             reinvested), so the distribution policy does not change them.
# Every benchmark is a listing on the home market of its index, in the local
# currency (USD, EUR, GBp): it closes with the stocks it stands for, so daily
# betas pair synchronous returns. MSCI ACWI has no home market: its US listing
# trades in the index currency (USD). All have at least five years of history.
EXCHANGES = {"DE": "Xetra", "MI": "Borsa Italiana", "L": "London Stock Exchange"}


def exchange_of(ticker: str) -> str:
    return EXCHANGES.get(ticker.rsplit(".", 1)[-1], "") if "." in ticker else ""


def policy_of(fund_name: str) -> str:
    return "Accumulating" if "(acc)" in fund_name.lower() else ""


def describe_listing(ticker: str, fund_name: str, currency: str, exposure: str) -> str:
    """One line for the UI, stating only what the registry knows."""
    parts = [ticker, exchange_of(ticker), currency, f"{exposure} exposure"]
    policy = policy_of(fund_name)
    parts.append(policy.lower() + " (per the fund name)" if policy
                 else "distribution policy not stated")
    return ", ".join(p for p in parts if p)


GLOBAL = BenchmarkDef("ACWI", "iShares MSCI ACWI ETF", "USD", "WORLD",
                      policy=policy_of("iShares MSCI ACWI ETF"))

REGISTRY = {d.id: dataclasses.replace(d, policy=policy_of(d.benchmark_name)) for d in (
    IndexDef("sp100", "S&P 100", tuple(SP100), "United States", "OEF",
             "iShares S&P 100 ETF", "USD", "United States",
             alternative="^OEX"),
    IndexDef("dax40", "DAX 40", tuple(DAX40), "Germany", "EXS1.DE",
             "iShares Core DAX UCITS ETF (DE)", "EUR", "Germany", alternative="^GDAXI"),
    IndexDef("ftsemib", "FTSE MIB", tuple(FTSEMIB40), "Italy", "MIBA.MI",
             "iShares FTSE MIB UCITS ETF EUR (Acc)", "EUR", "Italy",
             alternative="FTSEMIB.MI", aliases=("FTSE MIB 40",)),
    IndexDef("ftse100", "FTSE 100", tuple(FTSE100), "United Kingdom", "CUKX.L",
             "iShares Core FTSE 100 UCITS ETF (Acc)", "GBp", "United Kingdom",
             alternative="^FTSE", aliases=("FTSE 100 (top 50)", "FTSE 100 Top 50")),
)}

INDICES = {d.name: list(d.constituents) for d in REGISTRY.values()}
# group names used by earlier versions (session filters, selections): read as the
# current name
LEGACY_GROUPS = {a: d.name for d in REGISTRY.values() for a in d.aliases}
# exchange rates for the analysis currencies. One direction per pair: the inverse
# (e.g. EURGBP = 1 / GBPEUR) and crosses through USD or GBP (e.g. EURCHF = GBPCHF /
# GBPEUR) are derived by fx.resolve_rate.
FX = ["EURUSD=X", "GBPUSD=X", "GBPEUR=X", "GBPCHF=X", "GBPJPY=X"]
# risk-free rates (type Risk-free): €STR (ECB) for EUR, ^IRX for USD, SONIA (Bank
# of England) for GBP
RATES = ["ESTR", "^IRX", "SONIA"]
# Tradable total-return proxy for MSCI ACWI (not the official index level).
GLOBAL_BENCHMARK = GLOBAL.ticker
# Exposure geography and trading currency of the benchmark listings.
BENCHMARK_MARKETS = {GLOBAL.ticker: (GLOBAL.exposure, GLOBAL.currency),
                     **{d.benchmark: (d.exposure, d.benchmark_currency)
                        for d in REGISTRY.values()}}
# display name -> default local benchmark (kept for callers by name)
LOCAL_BENCHMARKS = {d.name: d.benchmark for d in REGISTRY.values()}
# stable id -> default local benchmark
LOCAL_BY_ID = {d.id: d.benchmark for d in REGISTRY.values()}


def core_tickers() -> list:
    """The core data shipped in seed/ and always updated: exchange rates and
    risk-free rates and the five default beta benchmark ETFs. Other stocks, ETFs and index levels are
    in the catalog or added as custom tickers, and downloaded on demand."""
    return FX + RATES + [GLOBAL_BENCHMARK, *(d.benchmark for d in REGISTRY.values()
                                             if d.core)]


def catalog_tickers() -> list:
    """Every instrument of the shipped lists (catalog/assets.csv is built from them)."""
    out = []
    for tks in list(INDICES.values()) + [core_tickers()]:
        out += [t for t in tks if t not in out]
    return out


def group_name(name: str) -> str:
    """The current name of a market group (an earlier name maps to it)."""
    return LEGACY_GROUPS.get(name, name)


def membership(ticker: str) -> str:
    """The shipped indices the ticker belongs to ("" for none)."""
    return ", ".join(name for name, tks in INDICES.items() if ticker in tks)


def official_ids(ticker: str) -> list:
    """Stable ids of the shipped indices the ticker belongs to."""
    return [d.id for d in REGISTRY.values() if ticker in d.constituents]


def id_of(name: str):
    """The stable id of a shipped index from its id, display name or an
    earlier name (None if unknown)."""
    if name in REGISTRY:
        return name
    name = group_name(name)
    return next((d.id for d in REGISTRY.values() if d.name == name), None)
