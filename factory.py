from typing import Sequence

from market_data import MarketDataFetcher
from portfolio import Instrument, Portfolio

def create_portfolio(
    instruments: Sequence[Instrument],
    weights: dict[str, float],
    fetcher: MarketDataFetcher,
    base_currency: str = "PLN",
    name: str = "Portfel",
    start_date: str | None = "2000-01-01",
) -> Portfolio:
    """Automatycznie wykrywa waluty obce w instrumentach, pobiera kursy i buduje Portfel."""
    foreign_currencies = {
        inst.currency for inst in instruments if inst.currency != base_currency
    }
    fx_rates = {
        curr: fetcher.get_fx_rate(curr, to_currency=base_currency, start_date=start_date)
        for curr in foreign_currencies
    }
    return Portfolio(
        instruments=instruments,
        weights=weights,
        name=name,
        base_currency=base_currency,
        fx_rates=fx_rates,
    )