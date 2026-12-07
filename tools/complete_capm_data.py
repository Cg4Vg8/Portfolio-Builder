"""One-time release data preparation; run with network + requirements.txt.

The global and four local benchmark ETFs are staged before publication. New FTSE catalog rows get provider metadata;
no stock history is shipped. Existing histories and metadata are retained.
Exit nonzero on unresolved data: never generate synthetic market prices.
Run in a development checkout, not a live app's working directory.
"""
import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import cache_store as cs
import catalog
import indices


def atomic_csv(df, path):
    cs._atomic_write(path, lambda p: df.to_csv(p, index=False))


def prepare_seed():
    tickers = [indices.GLOBAL_BENCHMARK, *indices.LOCAL_BENCHMARKS.values()]
    seed = ROOT / 'seed'
    old_cache = cs.CACHE_DIR
    old_env = {k: os.environ.get(k) for k in ('OHLCV_NO_SEED','OHLCV_USERS_DIR','OHLCV_USER_SPACE')}
    try:
        with tempfile.TemporaryDirectory(prefix='benchmark-release-') as name:
            work = Path(name)
            cs.CACHE_DIR = work / 'cache'
            cs.CACHE_DIR.mkdir()
            os.environ.update(OHLCV_NO_SEED='1', OHLCV_USERS_DIR=str(work/'users'), OHLCV_USER_SPACE='release')
            staged = []
            cat = catalog.load().copy().set_index('Ticker')
            for ticker in tickers:
                df, source = cs.get_data(ticker, extras=True, start=cs.FULL, add=False)
                if df is None or 'Adj Close' not in df or df.empty:
                    raise RuntimeError(f'{ticker}: missing adjusted history ({source})')
                adj = df['Adj Close']
                if not (df.index.is_unique and df.index.is_monotonic_increasing and
                        np.isfinite(adj).all() and (adj > 0).all()):
                    raise RuntimeError(f'{ticker}: invalid adjusted prices')
                expected = cs.expected_last_session(ticker)
                if df.index.min() > expected-pd.DateOffset(years=5) or df.index.max() < expected-pd.Timedelta(days=7):
                    raise RuntimeError(f'{ticker}: insufficient coverage through {expected.date()}')
                previous = seed / f'{cs.file_stem(ticker)}.parquet'
                if previous.exists():
                    old = pd.read_parquet(previous, columns=['Adj Close']).index
                    if df.index.min() > old.min() or df.index.max() < old.max():
                        raise RuntimeError(f'{ticker}: refusing to shorten shipped coverage')
                if len(df) / ((df.index[-1]-df.index[0]).days / 365.25) < 0.85*252:
                    raise RuntimeError(f'{ticker}: insufficient daily observations')
                info = cs._read_meta_ro(ticker).get('info') or {}
                if info.get('type') != 'ETF' or not info.get('currency') or not info.get('name'):
                    raise RuntimeError(f'{ticker}: incomplete ETF metadata')
                country, currency = indices.BENCHMARK_MARKETS[ticker]
                if info["currency"] != currency:
                    raise RuntimeError(f'{ticker}: expected listing currency {currency}, got {info["currency"]}')
                info = {**info, "country": country}
                pq, js = cs._read_paths(ticker)
                import json
                metadata = json.loads(js.read_text())
                metadata["info"] = info
                js.write_text(json.dumps(metadata, indent=1))
                if not (pq.is_file() and js.is_file()):
                    raise RuntimeError(f'{ticker}: missing Parquet/JSON pair')
                staged.extend((pq, js))
                for field in ('Name', 'Type', 'Currency', 'Exchange', 'Country'):
                    if info.get(field.lower()):
                        cat.loc[ticker, field] = info[field.lower()]
                cat.loc[ticker, 'From'] = str(df.index.min().date())
                print(f'{ticker}: {len(df)} daily prices, {df.index.min().date()} .. {df.index.max().date()}', flush=True)
            for path in staged:
                cs._atomic_write(seed/path.name, lambda tmp, src=path: shutil.copyfile(src,tmp))
            atomic_csv(cat.reset_index().sort_values('Ticker')[catalog.COLUMNS], catalog.CATALOG)
    finally:
        cs.CACHE_DIR = old_cache
        for k,v in old_env.items():
            if v is None: os.environ.pop(k,None)
            else: os.environ[k]=v


def prepare_metadata():
    cat = catalog.load().copy()
    bad = []
    # Only new/unresolved FTSE rows. Preserve known metadata and don't download
    # 50 complete histories just to obtain descriptive fields.
    todo = cat[(cat.Index=='FTSE 100') & ((cat.Currency=='') | (cat.Country=='') | (cat.From==''))]
    for i, row in todo.iterrows():
        ticker = row.Ticker
        try:
            info = cs.fetch_info(ticker)
            cs._yahoo_gate()
            chart = cs.yf.Ticker(ticker).get_history_metadata() or {}
            if str(chart.get('symbol','')).upper() != ticker.upper():
                raise ValueError('Yahoo did not confirm exact symbol')
            if not chart.get('currency') or not info.get('country') or not info.get('name'):
                raise ValueError('Unverified currency, domicile or name')
            if not chart.get('firstTradeDate'):
                raise ValueError('No verified first-trade date')
            fields = {'Name':info['name'], 'Type':info.get('type') or row.Type,
                      'Currency':chart['currency'], 'Country':info['country'],
                      'Sector':info.get('sector') or row.Sector,
                      'Industry':info.get('industry') or row.Industry,
                      'Exchange':info.get('exchange') or chart.get('exchangeName') or row.Exchange,
                      'From':str(pd.to_datetime(chart['firstTradeDate'],unit='s',utc=True).date())}
            for k,v in fields.items(): cat.at[i,k]=v
            print(f'{ticker}: verified {fields["Currency"]}, {fields["Country"]}',flush=True)
        except Exception as e:
            bad.append((ticker,str(e)))
            print(f'{ticker}: UNRESOLVED — {e}',flush=True)
    # Keep successful verifications; rerunning is incremental. Failed rows
    # remain visibly incomplete, never filled with guessed currencies/dates.
    atomic_csv(cat,catalog.CATALOG)
    if bad:
        raise RuntimeError(f'{len(bad)} unresolved FTSE metadata rows: {[t for t,_ in bad]}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--seed-only',action='store_true')
    mode.add_argument('--metadata-only',action='store_true')
    args=parser.parse_args()
    if not args.metadata_only: prepare_seed()
    if not args.seed_only: prepare_metadata()


if __name__=='__main__':
    main()
