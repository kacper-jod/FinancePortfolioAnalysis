import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd


def pokaz_wykres_portfeli(
    wyceny: dict[str, pd.Series],
    tytul: str = "Wycena portfela w czasie (PLN)",
    skala_log: bool = False,
) -> None:
    """Rysuje jedną lub wiele serii wycen portfela (pd.Series) na wspólnym wykresie."""
    fig, ax = plt.subplots(figsize=(12, 6))

    for nazwa, seria in wyceny.items():
        ax.plot(seria.index, seria.values, label=nazwa, linewidth=1.8)

    ax.set_title(tytul, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Data")
    ax.set_ylabel("Wartość portfela [PLN]")

    if skala_log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(mticker.ScalarFormatter())

    # Formatowanie osi Y z separatorem tysięcy (np. 125 000 PLN)
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{x:,.0f} PLN".replace(",", " "))
    )

    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    plt.show()