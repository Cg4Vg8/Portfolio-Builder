"""Lightweight CAPM defaults and saved-settings validation; no network or solver."""
import math

from data.indices import GLOBAL_BENCHMARK as GLOBAL  # noqa: F401
from data.indices import LOCAL_BENCHMARKS as LOCAL  # noqa: F401  (re-exported)
from data.indices import LOCAL_BY_ID

SAMPLE = "Historical sample"
LEDOIT_WOLF = "Ledoit–Wolf"                       # target: scaled identity (2004)
INDEX_GLOBAL = "Index model (global)"             # single index: MSCI ACWI
INDEX_LOCAL = "Index model (local)"               # each title on its market's index
INDEX_MODELS = (INDEX_GLOBAL, INDEX_LOCAL)
COV_ESTIMATORS = (SAMPLE, LEDOIT_WOLF, INDEX_GLOBAL, INDEX_LOCAL)
# Earlier versions offered two more Ledoit–Wolf targets: they now load as the
# scaled-identity Ledoit–Wolf, the one estimator of that family kept.
LEGACY_COV = {"Ledoit–Wolf (constant correlation)": LEDOIT_WOLF,
              "Ledoit–Wolf (single index)": LEDOIT_WOLF}
# Return frequency of the covariance matrix. Automatic = weekly when the titles
# trade in markets that close at different times (frontier.closing_region).
COV_FREQUENCIES = ("Automatic", "Daily", "Weekly")

def local_key(group_id: str) -> str:
    """Settings key of the local benchmark of a shipped index (stable id)."""
    return f'mk_capm_local_{group_id}'


# Earlier versions stored the local benchmarks by position (mk_capm_local_0..3,
# in the order S&P 100, DAX 40, FTSE MIB, FTSE 100): read as the stable ids.
LEGACY_LOCAL_KEYS = {f'mk_capm_local_{i}': local_key(g)
                     for i, g in enumerate(('sp100', 'dax40', 'ftsemib', 'ftse100'))}


# Benchmarks shipped by earlier versions (EUR listings on Xetra) -> the home
# market listings in local currency. Only the old DEFAULTS are replaced: a
# benchmark the user typed stays as it is.
LEGACY_BENCHMARKS = {'mk_capm_global': ('IUSQ.DE', 'ACWI'),
                     local_key('sp100'): ('SXR8.DE', 'OEF'),
                     local_key('ftse100'): ('SXRW.DE', 'CUKX.L')}


def migrate_settings(s):
    """Rename legacy positional CAPM keys in place (a new key already present
    wins); returns `s`. Used by saved portfolios, backups and the session."""
    if isinstance(s, dict):
        for k in ('mk_cov_estimator', 'bl_cov_estimator'):
            if s.get(k) in LEGACY_COV:
                s[k] = LEGACY_COV[s[k]]
        for old, new in LEGACY_LOCAL_KEYS.items():
            if old in s:
                v = s.pop(old)
                s.setdefault(new, v)
        replaced = {}
        for k, (old, new) in LEGACY_BENCHMARKS.items():
            if s.get(k) == old:
                s[k], replaced[old] = new, new
        premiums, mapping = s.get('mk_capm_premiums'), s.get('mk_capm_mapping')
        if replaced and isinstance(premiums, dict):     # manual premiums follow their benchmark
            for old, new in replaced.items():
                if old in premiums and new not in premiums:
                    premiums[new] = premiums.pop(old)
        if replaced and isinstance(mapping, dict):
            s['mk_capm_mapping'] = {t: replaced.get(b, b) for t, b in mapping.items()}
    return s


DEFAULTS = {'mk_estimator': 'Historical', 'mk_capm_mode': 'Global',
            'mk_capm_global': GLOBAL, 'mk_capm_years': 5,
            'mk_capm_frequency': 'Weekly', 'mk_capm_premium_mode': 'Historical',
            'mk_cov_estimator': SAMPLE, 'mk_cov_frequency': 'Automatic', 'mk_capm_beta_adjusted': False,
            'mk_capm_beta_shrinkage': 100/3, 'mk_capm_alpha': 50.0, 'mk_capm_compare': False, **{local_key(g): t for g, t in LOCAL_BY_ID.items()}}
KEYS = tuple(DEFAULTS) + ('mk_capm_mapping', 'mk_capm_premiums')
FREQUENCIES = {'Daily': 252, 'Weekly': 52, 'Monthly': 12}


def _in_range(v, low, high):
    return type(v) in (int, float) and low <= v <= high and math.isfinite(v)


def validate_settings(s, valid_ticker):
    migrate_settings(s)
    for k in DEFAULTS:
        if k not in s:
            continue
        v = s[k]
        if k == 'mk_estimator': ok = v in ('Historical', 'CAPM', 'Hybrid')
        elif k == 'mk_capm_mode': ok = v in ('Global', 'Local')
        elif k == 'mk_capm_frequency': ok = isinstance(v,str) and v in FREQUENCIES
        elif k == 'mk_capm_premium_mode': ok = v in ('Manual', 'Historical')
        elif k == 'mk_capm_years': ok = type(v) is int and v in (1,3,5,10,20)
        elif k == 'mk_cov_estimator': ok = isinstance(v, str) and v in COV_ESTIMATORS
        elif k == 'mk_cov_frequency': ok = isinstance(v, str) and v in COV_FREQUENCIES
        elif k == 'mk_capm_beta_shrinkage': ok = _in_range(v, 0, 100)
        elif k in ('mk_capm_compare', 'mk_capm_beta_adjusted'): ok = isinstance(v, bool)
        elif k == 'mk_capm_alpha': ok = _in_range(v, 0, 100)
        else: ok = isinstance(v,str) and valid_ticker(v)
        if not ok: raise ValueError(f'Invalid CAPM setting: {k}')
    for k in ('mk_capm_mapping','mk_capm_premiums'):
        if k not in s: continue
        v = s[k]
        if not isinstance(v,dict) or len(v)>1000: raise ValueError(f'Invalid {k}')
        for t,x in v.items():
            if not isinstance(t,str) or not valid_ticker(t): raise ValueError(f'Invalid ticker in {k}')
            if k.endswith('mapping'):
                ok = isinstance(x,str) and valid_ticker(x)
            else: ok = _in_range(x, -100, 100)
            if not ok: raise ValueError(f'Invalid value in {k}')
