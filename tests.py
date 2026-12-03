from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from market_data import AssetData, MarketDataFetcher
from portfolio import Portfolio
from factory import create_portfolio

def _create_test_ticker(
        ticker: str,
        currency: str,
        dates: pd.DatetimeIndex,
        prices: list[float]
) -> AssetData :
    df = pd.DataFrame(
        {"close": prices, "adj_close": prices},
        index = dates
    )
    return AssetData(
        ticker = ticker,
        currency = currency,
        prices = df,
        fetched_at=datetime(2024,1,1)
    )

def test_currency_and_date_break():
    dates = pd.to_datetime(["2024-01-02","2024-01-03","2024-01-04"])
    test_stock = _create_test_ticker("FAKE_US", "USD", dates, [100.0, 150.0, 200.0])

    usd_pln = pd.Series([4.0, np.nan, 5.0], index=dates, name="USD/PLN")

    portfolio = Portfolio(
        instruments=[test_stock],
        weights={"FAKE_US": 1.0},
        base_currency="PLN",
        fx_rates={"USD": usd_pln}
    )

    wycena = portfolio.wycena(initial_capital=10_000.0, rebalance="none")

    assert len(wycena) == 3
    assert wycena.iloc[0] == pytest.approx(10_000.0)
    assert wycena.iloc[1] == pytest.approx(15_000.0)
    assert wycena.iloc[2] == pytest.approx(25_000.0)

def test_frozen_history_aapl():
    fetcher = MarketDataFetcher()
    aapl = fetcher.get_historical_prices("AAPL", start_date="2020-01-01")

    portfel = create_portfolio(
        instruments=[aapl],
        weights={"AAPL": 1.0},
        fetcher = fetcher,
        base_currency = "PLN",
        start_date = "2020-01-01"
    )

    okno_zamkniete = pd.date_range("2020-01-02","2023-12-29",freq="B")
    wycena = portfel.wycena(initial_capital = 10_000.0, dates=okno_zamkniete)

    assert wycena.index.min() == pd.Timestamp("2020-01-02")
    assert wycena.index.max() == pd.Timestamp("2023-12-29")

    ceny_aapl = aapl.adj_closes.loc["2020-01-02":"2023-12-29"]
    kurs_fx = fetcher.get_fx_rate("USD", "PLN", start_date="2020-01-01").reindex(ceny_aapl.index).ffill()

    oczekiwana_koncowa = 10_000.0 * (
        (ceny_aapl.iloc[-1] * kurs_fx.iloc[-1]) / (ceny_aapl.iloc[0] * kurs_fx.iloc[0])
    )

    assert wycena.iloc[-1] == pytest.approx(oczekiwana_koncowa, rel=1e-6)



