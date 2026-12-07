"""Lightweight CAPM defaults and saved-settings validation; no network or solver."""
from indices import GLOBAL_BENCHMARK as GLOBAL
import math
SAMPLE = "Historical sample"
LEDOIT_WOLF = "Ledoit–Wolf"
LOCAL = {'S&P 100': 'OEF', 'DAX 40': 'EXS1.DE', 'FTSE MIB': 'IMIB.MI', 'FTSE 100': 'ISF.L'}
DEFAULTS = {'mk_estimator': 'Historical', 'mk_capm_mode': 'Global',
            'mk_capm_global': GLOBAL, 'mk_capm_years': 5,
            'mk_capm_frequency': 'Daily', 'mk_capm_premium_mode': 'Manual',
            'mk_cov_estimator': SAMPLE, 'mk_capm_beta_adjusted': False,
            'mk_capm_beta_shrinkage': 100/3, 'mk_capm_alpha': 50.0, 'mk_capm_compare': False, **{f'mk_capm_local_{i}': t for i,t in enumerate(LOCAL.values())}}
KEYS = tuple(DEFAULTS) + ('mk_capm_mapping', 'mk_capm_premiums')
FREQUENCIES = {'Daily': 252, 'Weekly': 52, 'Monthly': 12}


def _in_range(v, low, high):
    return type(v) in (int, float) and low <= v <= high and math.isfinite(v)


def validate_settings(s, valid_ticker):
    for k in DEFAULTS:
        if k not in s:
            continue
        v = s[k]
        if k == 'mk_estimator': ok = v in ('Historical', 'CAPM', 'Hybrid')
        elif k == 'mk_capm_mode': ok = v in ('Global', 'Local')
        elif k == 'mk_capm_frequency': ok = isinstance(v,str) and v in FREQUENCIES
        elif k == 'mk_capm_premium_mode': ok = v in ('Manual', 'Historical')
        elif k == 'mk_capm_years': ok = type(v) is int and v in (1,3,5,10,20)
        elif k == 'mk_cov_estimator': ok = isinstance(v, str) and v in (SAMPLE, LEDOIT_WOLF)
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
