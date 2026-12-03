from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

import pandas as pd

logger = logging.getLogger(__name__)

RebalanceFrequency = Literal["none", "ME", "QE", "YE"]


@runtime_checkable
class StaticInstrument(Protocol):
    """
    Kontrakt dla instrumentów posiadających gotowy szereg cen (np. AssetData z market_data.py).
    Każdy obiekt mający te 3 właściwości automatycznie pasuje do portfela.
    """

    @property
    def ticker(self) -> str: ...

    @property
    def currency(self) -> str: ...

    @property
    def adj_closes(self) -> pd.Series: ...


@runtime_checkable
class DynamicInstrument(Protocol):
    """
    Kontrakt dla instrumentów wycenianych dynamicznie na zadanej siatce dat
    (np. opcje wyceniane modelem lub teoretyczne krzywe obligacji).
    """

    @property
    def ticker(self) -> str: ...

    @property
    def currency(self) -> str: ...

    def evaluate(self, dates: pd.DatetimeIndex) -> pd.Series: ...


Instrument = StaticInstrument | DynamicInstrument


@dataclass(frozen=True, slots=True)
class CustomInstrument:
    """
    Uniwersalny adapter dla własnych instrumentów (obligacje, opcje, lokaty, portfele syntetyczne).
    Możesz przekazać gotową serię cen LUB funkcję wyceniającą przyjmującą DatetimeIndex.
    """

    ticker: str
    currency: str
    prices: pd.Series | None = None
    valuation_fn: Callable[[pd.DatetimeIndex], pd.Series] | None = None

    def __post_init__(self) -> None:
        if self.prices is None and self.valuation_fn is None:
            raise ValueError(
                f"Instrument '{self.ticker}' musi mieć podane 'prices' lub 'valuation_fn'."
            )

    @property
    def adj_closes(self) -> pd.Series:
        if self.prices is None:
            raise AttributeError(
                f"Instrument '{self.ticker}' jest wyceniany dynamicznie — użyj evaluate(dates)."
            )
        series = self.prices.copy()
        series.name = self.ticker
        return series

    def evaluate(self, dates: pd.DatetimeIndex) -> pd.Series:
        if self.valuation_fn is not None:
            result = self.valuation_fn(dates)
            result.name = self.ticker
            return result
        return self.adj_closes.reindex(dates)


@dataclass(frozen=True, slots=True)
class Portfolio:
    """
    Niemutowalny portfel inwestycyjny obsługujący dowolne instrumenty spełniające kontrakt.
    """

    instruments: Sequence[Instrument]
    weights: dict[str, float]
    name: str = "Portfel"
    base_currency: str = "PLN"
    fx_rates: dict[str, pd.Series] | None = None
    _instrument_map: dict[str, Instrument] = field(init=False, repr=False)
    _clean_weights: dict[str, float] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.instruments:
            raise ValueError("Portfel musi zawierać co najmniej jeden instrument.")

        inst_map = {inst.ticker.strip().upper(): inst for inst in self.instruments}
        if len(inst_map) != len(self.instruments):
            raise ValueError("W portfelu znajdują się zduplikowane tickery instrumentów.")

        clean_weights = {k.strip().upper(): float(v) for k, v in self.weights.items()}

        if set(clean_weights.keys()) != set(inst_map.keys()):
            missing = set(inst_map.keys()) - set(clean_weights.keys())
            extra = set(clean_weights.keys()) - set(inst_map.keys())
            raise ValueError(
                f"Niezgodność tickerów między instrumentami a wagami. "
                f"Brakujące wagi: {missing or 'brak'}, nieznane wagi: {extra or 'brak'}."
            )

        weight_sum = sum(clean_weights.values())
        if not math.isclose(weight_sum, 1.0, abs_tol=1e-5):
            raise ValueError(
                f"Suma wag w portfelu musi wynosić 1.0 (100%), obecnie wynosi: {weight_sum:.6f}."
            )

        currencies = {inst.currency for inst in inst_map.values()}
        if set(currencies) - set({self.base_currency}) != set(self.fx_rates.keys()):
            missing = set(currencies) - set(self.fx_rates.keys())
            extra = set(self.fx_rates.keys()) - set(currencies)
            raise ValueError(
                f"Niezgodność walut między instrumentami a Portfelem. "
                f"Brakujące waluty: {missing or 'brak'}, nieznane waluty: {extra or 'brak'}."
            )
            
        object.__setattr__(self, "_instrument_map", inst_map)
        object.__setattr__(self, "_clean_weights", clean_weights)

    def with_weights(self, new_weights: dict[str, float], name: str | None = None) -> Portfolio:
        """
        Tworzy nowy wariant portfela na tych samych danych, ale z innymi proporcjami.
        Idealne do szybkiego porównywania strategii alokacji.
        """
        return Portfolio(
            instruments=self.instruments,
            weights=new_weights,
            name=name or self.name,
            base_currency=self.base_currency,
            fx_rates=self.fx_rates
        )

    def aligned_prices(self, dates: pd.DatetimeIndex | None = None) -> pd.DataFrame:
        """
        Zwraca tabelę cen wszystkich instrumentów przyciętą do części wspólnej dat (inner join).
        """
        static_series: dict[str, pd.Series] = {}
        dynamic_instruments: list[DynamicInstrument] = []

        for ticker, inst in self._instrument_map.items():
            # Jeśli instrument jest dynamiczny (ma valuation_fn bez gotowej serii), odkładamy go na krok 2
            if isinstance(inst, CustomInstrument) and inst.prices is None:
                dynamic_instruments.append(inst)
            elif isinstance(inst, StaticInstrument):
                s = inst.adj_closes.copy()
                s.name = ticker
                static_series[ticker] = s
            elif isinstance(inst, DynamicInstrument):
                dynamic_instruments.append(inst)
            else:
                raise TypeError(f"Nieobsługiwany typ instrumentu: {type(inst)}")

        # Krok 1: Ustalamy część wspólną dat ze wszystkich instrumentów statycznych (np. akcji)
        if static_series:
            df = pd.concat(static_series.values(), axis=1, join="inner").dropna()
            if dates is not None:
                df = df.loc[df.index.intersection(dates)]
            common_dates = df.index
        elif dates is not None:
            df = pd.DataFrame(index=dates)
            common_dates = dates
        else:
            raise ValueError(
                "Portfel zawiera wyłącznie instrumenty dynamiczne — podaj parametr 'dates'."
            )

        if common_dates.empty:
            raise ValueError("Brak wspólnych dat dla instrumentów w portfelu.")

        # Krok 2: Wyceniamy instrumenty dynamiczne na dokładnie tych samych datach
        if dynamic_instruments:
            dynamic_series = [inst.evaluate(common_dates) for inst in dynamic_instruments]
            dynamic_df = pd.concat(dynamic_series, axis=1)
            df = pd.concat([df, dynamic_df], axis=1, join="inner").dropna()

        if df.empty:
            raise ValueError("Brak wspólnych dat po uwzględnieniu instrumentów dynamicznych.")

        # Krok 3: Przewalutowanie instrumentów wycenianych w walutach obcych do base_currency
        if self.fx_rates:
            for ticker, inst in self._instrument_map.items():
                if inst.currency != self.base_currency:
                    raw_fx = self.fx_rates[inst.currency]
                    # Dopasowujemy kurs do sesji giełdowych portfela i uzupełniamy ewentualne luki świąteczne
                    aligned_fx = raw_fx.reindex(df.index).ffill().bfill()
                    df[ticker] = df[ticker] * aligned_fx

        # Zachowujemy kolejność kolumn zgodną z definicją portfela
        return df[list(self._instrument_map.keys())]

    def wycena_szczegolowa(
        self,
        initial_capital: float = 10_000.0,
        rebalance: RebalanceFrequency = "none",
        dates: pd.DatetimeIndex | None = None,
    ) -> pd.DataFrame:
        """
        Zwraca DataFrame z wartością każdego składnika w czasie na wspólnych datach.

        Args:
            initial_capital: Kapitał początkowy w dniu startu wspólnej historii.
            rebalance: Częstotliwość przywracania wag:
                - 'none': Buy & Hold (wagi ustawione tylko na starcie)
                - 'ME': koniec miesiąca (Month End)
                - 'QE': koniec kwartału (Quarter End)
                - 'YE': koniec roku (Year End)
        """
        prices_df = self.aligned_prices(dates=dates)
        weights_series = pd.Series(self._clean_weights)

        # Tryb Buy & Hold — w pełni zwektoryzowane obliczenie bez pętli
        if rebalance == "none":
            growth = prices_df / prices_df.iloc[0]
            return growth.mul(weights_series * initial_capital, axis=1)

        # Tryb z okresowym rebalancingiem
        periods = prices_df.index.to_period(rebalance[0])  # 'M', 'Q' lub 'Y'
        change_indices = [
            i for i in range(len(periods) - 1) if periods[i] != periods[i + 1]
        ]
        boundaries = [0, *change_indices, len(prices_df) - 1]

        chunks: list[pd.DataFrame] = []
        current_capital = initial_capital

        for idx in range(len(boundaries) - 1):
            start_i = boundaries[idx]
            end_i = boundaries[idx + 1]

            chunk_prices = prices_df.iloc[start_i : end_i + 1]
            chunk_growth = chunk_prices / chunk_prices.iloc[0]
            chunk_positions = chunk_growth.mul(weights_series * current_capital, axis=1)

            current_capital = float(chunk_positions.iloc[-1].sum())
            # Pomijamy pierwszy wiersz w kolejnych przedziałach, aby nie dublować daty granicznej
            chunks.append(chunk_positions if idx == 0 else chunk_positions.iloc[1:])

        return pd.concat(chunks, axis=0)

    def wycena(
        self,
        initial_capital: float = 10_000.0,
        rebalance: RebalanceFrequency = "none",
        dates: pd.DatetimeIndex | None = None,
    ) -> pd.Series:
        """
        Główna metoda wyceny: zwraca serię czasową (indeks = wspólne daty, wartość = wycena portfela).
        """
        breakdown = self.wycena_szczegolowa(
            initial_capital=initial_capital,
            rebalance=rebalance,
            dates=dates,
        )
        total = breakdown.sum(axis=1)
        total.name = self.name
        return total


# --- Przykład użycia i porównania wariantów ---
if __name__ == "__main__":
    from market_data import MarketDataFetcher

    fetcher = MarketDataFetcher()
    exus = fetcher.get_historical_prices("EXUS.L")
    jreb = fetcher.get_historical_prices("JREB.MI")
    # vuaa = fetcher.get_historical_prices("VUAA.L")
    wig40 = fetcher.get_historical_prices("ETFBM40TR.WA")
    wig20 = fetcher.get_historical_prices("ETFBW20TR.WA")
    pzugold = fetcher.get_historical_prices("ETFPZUGOLD.WA")

    # Przykład własnego instrumentu (np. obligacja rosnąca stabilnie o 4.5% rocznie)
    def wycena_obligacji_ROR(dates: pd.DatetimeIndex) -> pd.Series:
        years_elapsed = (dates - dates[0]).days / 365.25
        return pd.Series(100.0 * (1.04**years_elapsed), index=dates)

    obligacja = CustomInstrument(
        ticker="OBLIGACJA ROR",
        currency="PLN",
        valuation_fn=wycena_obligacji_ROR,
    )

    zloty_motyl = Portfolio(
        instruments=[exus, jreb, pzugold, wig20, wig40, obligacja],
        weights={
            "EXUS.L": 0.2, 
            "JREB.MI": 0.1, 
            "ETFBM40TR.WA": 0.1, 
            "ETFBW20TR.WA": 0.1,
            "ETFPZUGOLD.WA": 0.2,
            "Obligacja ROR": 0.3
            },
        name="Złoty motyl",
    )

    wycena = zloty_motyl.wycena(10000, rebalance="none")

    print(f"Portfel: {wycena.name}")
    print(f"Wspólny okres analizy: {wycena.index.min().date()} -> {wycena.index.max().date()}")
    print(f"Wartość początkowa: {wycena.iloc[0]:,.2f}")
    print(f"Wartość końcowa:    {wycena.iloc[-1]:,.2f}")
    print("\nOstatnie 5 notowań:")
    print(wycena.tail().round(2))