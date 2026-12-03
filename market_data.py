from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd
import yfinance as yf

# Konfiguracja loggera zamiast zwykłych print() — łatwo wyciszyć lub zapisać do pliku
logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AssetData:
    """
    Niemutowalny kontener na dane rynkowe pojedynczego waloru.
    To ten obiekt przekazujesz do innych modułów (np. wycen, analizy portfela).
    """

    ticker: str
    currency: str
    prices: pd.DataFrame
    fetched_at: datetime

    @property
    def latest_price(self) -> float:
        """Zwraca ostatnią dostępną cenę zamknięcia."""
        return float(self.prices["close"].iloc[-1])

    @property
    def adj_closes(self) -> pd.Series:
        """Seria cen skorygowanych o dywidendy i splity (kluczowa do liczenia stóp zwrotu)."""
        return self.prices["adj_close"]

    @property
    def daily_returns(self) -> pd.Series:
        """Dzienne logarytmiczne lub procentowe stopy zwrotu."""
        return self.adj_closes.pct_change().dropna()


class MarketDataFetcher:
    """
    Klasa odpowiedzialna za pobieranie, standaryzację i lokalne buforowanie danych.
    """

    def __init__(self, cache_dir: str | Path | None = ".cache/market_data") -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_historical_prices(
        self,
        ticker: str,
        start_date: str | None = "2000-01-01",
        force_refresh: bool = False,
    ) -> AssetData:
        """
        Pobiera dane historyczne dla podanego tickera.

        Args:
            ticker: Symbol spółki/ETF (np. 'AAPL', 'MSFT', 'PKO.WA', 'CDR.WA').
            start_date: Data początkowa 'YYYY-MM-DD'. Podaj None, aby pobrać absolutne maksimum.
            force_refresh: Jeśli True, ignoruje lokalny cache i pobiera świeże dane z sieci.
        """
        clean_ticker = ticker.strip().upper()
        cache_file = self._get_cache_path(clean_ticker, start_date)

        # 1. Próba odczytu z lokalnego dysku (szybka praca offline / brak limitów API)
        if cache_file and cache_file.exists() and not force_refresh:
            logger.info("Wczytywanie %s z lokalnego cache: %s", clean_ticker, cache_file)
            df = pd.read_parquet(cache_file)
            currency = str(df.attrs.get("currency", "UNKNOWN"))
            fetched_at = datetime.fromtimestamp(cache_file.stat().st_mtime)
            return AssetData(
                ticker=clean_ticker,
                currency=currency,
                prices=df,
                fetched_at=fetched_at,
            )

        # 2. Pobieranie z Yahoo Finance
        logger.info("Pobieranie %s z internetu (od: %s)...", clean_ticker, start_date or "MAX")
        yf_ticker = yf.Ticker(clean_ticker)

        if start_date:
            raw_df = yf_ticker.history(start=start_date, auto_adjust=False)
        else:
            raw_df = yf_ticker.history(period="max", auto_adjust=False)

        if raw_df.empty:
            raise ValueError(f"Brak danych dla tickera '{clean_ticker}'. Sprawdź poprawność symbolu.")

        currency = self._extract_currency(yf_ticker)
        clean_df = self._normalize_dataframe(raw_df, currency)

        # 3. Zapis do cache
        if cache_file:
            clean_df.to_parquet(cache_file)

        return AssetData(
            ticker=clean_ticker,
            currency=currency,
            prices=clean_df,
            fetched_at=datetime.now(),
        )

    def get_fx_rate(
        self,
        from_currency: str,
        to_currency: str = "PLN",
        start_date: str | None = "2000-01-01",
        force_refresh: bool = False,
    ) -> pd.Series:
        """Zwraca serię historycznych kursów wymiany (np. ile PLN kosztuje 1 jednostka from_currency)."""
        src = from_currency.strip()
        dst = to_currency.strip().upper()

        # Obsługa pensów brytyjskich (GBp -> GBP / 100)
        multiplier = 1.0
        if src == "GBp":
            src = "GBP"
            multiplier = 0.01
        else:
            src = src.upper()

        if src == dst:
            raise ValueError("Waluta źródłowa i docelowa są identyczne — kurs wynosi 1.0.")

        fx_ticker = f"{src}{dst}=X"
        fx_data = self.get_historical_prices(
            ticker=fx_ticker,
            start_date=start_date,
            force_refresh=force_refresh,
        )
        series = fx_data.adj_closes * multiplier
        series.name = f"{from_currency}/{dst}"
        return series

    def _normalize_dataframe(self, df: pd.DataFrame, currency: str) -> pd.DataFrame:
        """Standaryzuje nazwy kolumn, typy danych i usuwa strefy czasowe z indeksu."""
        normalized = df.copy()

        # Usunięcie strefy czasowej z dat (zapobiega błędom przy łączeniu GPW i giełd z USA)
        if isinstance(normalized.index, pd.DatetimeIndex) and normalized.index.tz is not None:
            normalized.index = normalized.index.tz_localize(None)
        normalized.index.name = "date"

        # Zamiana nazw kolumn na snake_case (np. 'Adj Close' -> 'adj_close')
        normalized.columns = [
            col.strip().lower().replace(" ", "_") for col in normalized.columns
        ]

        # Zachowujemy walutę w metadanych DataFrame (Parquet ją zapamięta)
        normalized.attrs["currency"] = currency
        return normalized

    @staticmethod
    def _extract_currency(yf_ticker: yf.Ticker) -> str:
        try:
            return str(yf_ticker.fast_info["currency"] or "UNKNOWN")
        except Exception:
            return "UNKNOWN"

    def _get_cache_path(self, ticker: str, start_date: str | None) -> Path | None:
        if not self.cache_dir:
            return None
        tag = start_date if start_date else "max"
        safe_ticker = ticker.replace(".", "_")
        return self.cache_dir / f"{safe_ticker}_{tag}.parquet"

def backfill_asset(
    target: AssetData,
    proxy: AssetData,
    annual_fee_diff: float = 0.0,
) -> AssetData:
    """
    Wydłuża historię młodego instrumentu (target) wstecz, wykorzystując dzienne
    stopy zwrotu starszego instrumentu zastępczego (proxy).

    Args:
        target: Docelowy instrument z krótką historią (np. EXUS.L od 2024 r.).
        proxy: Starszy instrument o zbliżonej ekspozycji (np. EFA od 2001 r.).
        annual_fee_diff: Różnica w rocznym TER (TER_proxy - TER_target), np. 0.0017
                         dodaje +0.17% rocznie do stóp zwrotu proxy przed datą startu targetu.
    """
    if target.currency != proxy.currency:
        raise ValueError(
            f"Niezgodność walut przy backfillingu: {target.ticker} ({target.currency}) "
            f"vs {proxy.ticker} ({proxy.currency}). Oba muszą być w tej samej walucie."
        )

    target_prices = target.prices.copy()
    proxy_prices = proxy.prices.copy()

    common_dates = target_prices.index.intersection(proxy_prices.index)
    if common_dates.empty:
        raise ValueError(
            f"Brak wspólnych dat między {target.ticker} a {proxy.ticker} do zszycia serii."
        )

    # Pierwszy wspólny dzień sesyjny — punkt styku obu szeregów
    stitch_date = common_dates.min()

    # Wycinamy historię proxy ściśle przed punktem styku (włącznie z nim do policzenia zwrotów)
    hist_proxy = proxy_prices.loc[:stitch_date].copy()
    proxy_returns = hist_proxy["adj_close"].pct_change().fillna(0.0)

    if annual_fee_diff != 0.0:
        daily_fee_adj = annual_fee_diff / 252.0
        proxy_returns = proxy_returns + daily_fee_adj

    # Odtwarzamy ceny wstecz od punktu styku
    anchor_price = float(target_prices.loc[stitch_date, "adj_close"])
    # Skumulowany wzrost względem dnia stitch_date
    cum_growth = (1.0 + proxy_returns).cumprod()
    scale_factor = anchor_price / float(cum_growth.loc[stitch_date])
    synthetic_adj_close = cum_growth * scale_factor

    # Budujemy syntetyczny DataFrame dla okresu przed debiutem targetu
    pre_debut_dates = hist_proxy.index[hist_proxy.index < stitch_date]
    synthetic_df = pd.DataFrame(index=pre_debut_dates)

    # Skalujemy pozostałe kolumny cenowe proporcjonalnie
    raw_scale = synthetic_adj_close.loc[pre_debut_dates] / hist_proxy.loc[pre_debut_dates, "adj_close"]
    for col in ["open", "high", "low", "close"]:
        if col in hist_proxy.columns:
            synthetic_df[col] = hist_proxy.loc[pre_debut_dates, col] * raw_scale

    synthetic_df["adj_close"] = synthetic_adj_close.loc[pre_debut_dates]
    if "volume" in hist_proxy.columns:
        synthetic_df["volume"] = 0.0

    # Łączymy syntetyczną przeszłość z prawdziwymi notowaniami targetu
    combined_df = pd.concat([synthetic_df, target_prices.loc[stitch_date:]], axis=0)
    combined_df.index.name = "date"
    combined_df.attrs["currency"] = target.currency

    logger.info(
        "Zasymulowano historię %s przy użyciu %s: nowy zakres %s -> %s",
        target.ticker,
        proxy.ticker,
        combined_df.index.min().date(),
        combined_df.index.max().date(),
    )

    return AssetData(
        ticker=target.ticker,
        currency=target.currency,
        prices=combined_df,
        fetched_at=target.fetched_at,
    )

# Przykład uruchomienia bezpośrednio tego pliku (do szybkich testów)
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    fetcher = MarketDataFetcher()
    # start_date=None pobiera całą dostępną historię (często od lat 80./90. dla USA)
    apple = fetcher.get_historical_prices("AAPL", start_date=None)

    print(f"\nTicker: {apple.ticker} ({apple.currency})")
    print(f"Zakres dat: {apple.prices.index.min().date()} -> {apple.prices.index.max().date()}")
    print(f"Liczba sesji: {len(apple.prices)}")
    print(f"Ostatnia cena: {apple.latest_price:.2f} {apple.currency}")
    print("\nOstatnie 5 wierszy:")
    print(apple.prices[["open", "high", "low", "close", "adj_close", "volume"]].tail())