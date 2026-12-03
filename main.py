import pandas as pd

from factory import create_portfolio
from charts import pokaz_wykres_portfeli
from portfolio import CustomInstrument, Portfolio
from market_data import MarketDataFetcher, backfill_asset

fetcher = MarketDataFetcher()
exus = fetcher.get_historical_prices("EXUS.L")
jreb = fetcher.get_historical_prices("JREB.MI")
# vuaa = fetcher.get_historical_prices("VUAA.L")
wig40 = fetcher.get_historical_prices("ETFBM40TR.WA")
wig20 = fetcher.get_historical_prices("ETFBW20TR.WA")
pzugold = fetcher.get_historical_prices("ETFPZUGOLD.WA")
gold4de = fetcher.get_historical_prices("4GLD.DE")

exus_raw = fetcher.get_historical_prices("EXUS.L", start_date=None)
efa_proxy = fetcher.get_historical_prices("EFA", start_date=None)

# EFA ma TER 0.32%, EXUS.L ma TER 0.15%, więc różnica to +0.0017 rocznie
exus_full = backfill_asset(
    target=exus_raw,
    proxy=efa_proxy,
    annual_fee_diff=0.0017,
)

# Przykład własnego instrumentu (np. obligacja rosnąca stabilnie o 4.5% rocznie)
def wycena_obligacji_ROR(dates: pd.DatetimeIndex) -> pd.Series:
    years_elapsed = (dates - dates[0]).days / 365.25
    return pd.Series(100.0 * (1.04**years_elapsed), index=dates)

obligacja = CustomInstrument(
    ticker="OBLIGACJA ROR",
    currency="PLN",
    valuation_fn=wycena_obligacji_ROR,
)

original_portfolio = create_portfolio(
    instruments=[exus, jreb, pzugold, wig20, wig40, obligacja],
    weights={
        "EXUS.L": 0.2, 
        "JREB.MI": 0.1, 
        "ETFBM40TR.WA": 0.1, 
        "ETFBW20TR.WA": 0.1,
        "ETFPZUGOLD.WA": 0.2,
        "Obligacja ROR": 0.3
        },
    fetcher=fetcher,
    base_currency="PLN"
)

zloty_motyl = create_portfolio(
    instruments=[exus_full, jreb, gold4de, wig20, wig40, obligacja],
    weights={
        "EXUS.L": 0.2, 
        "JREB.MI": 0.1, 
        "ETFBM40TR.WA": 0.1, 
        "ETFBW20TR.WA": 0.1,
        "4GLD.DE": 0.2,
        "Obligacja ROR": 0.3
        },
    fetcher=fetcher,
    base_currency="PLN"
)

wycena_PLN = zloty_motyl.wycena(10000, rebalance="none")

print(f"Portfel: {wycena_PLN.name}")
print(f"Wspólny okres analizy: {wycena_PLN.index.min().date()} -> {wycena_PLN.index.max().date()}")
print(f"Wartość początkowa: {wycena_PLN.iloc[0]:,.2f}")
print(f"Wartość końcowa:    {wycena_PLN.iloc[-1]:,.2f}")
print(f"Wartość maksymalna:    {wycena_PLN.max():,.2f}")
print("\nOstatnie 5 notowań:")
print(wycena_PLN.tail().round(2))
print("\nPoczątki każdej części portfela:\n")
print(f"{exus.ticker} start od {exus.prices.index[0]}\n")
print(f"{jreb.ticker} start od {jreb.prices.index[0]}\n")
print(f"{gold4de.ticker} start od {gold4de.prices.index[0]}\n")
print(f"{wig20.ticker} start od {wig20.prices.index[0]}\n")
print(f"{wig40.ticker} start od {wig40.prices.index[0]}\n")
# print(f"{obligacja.ticker} start od {obligacja.prices.index[0]}\n")
# for inst in [exus, jreb, gold4de, wig20, wig40, obligacja]:
#     print(f"{inst.ticker} start od {inst.prices.index[0]}\n")

pokaz_wykres_portfeli({"Zloty motyl":wycena_PLN})


# co ma najkrótszy czas?