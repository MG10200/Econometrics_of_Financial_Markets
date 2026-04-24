from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import jarque_bera, kurtosis, norm, probplot, skew
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "Guidi_Marco.xlsx"
SHEET_NAME = "Foglio2"
MAIN_OUTPUT_DIR = BASE_DIR / "guidi_marco_ex2_analysis"
MAIN_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = MAIN_OUTPUT_DIR / "ex2_time_series_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ASSET_COLUMNS = ["Price1", "Price2", "Price3"]
DATE_COLUMN = "obs"
MAX_LAGS = 30


def load_data(file_path: Path, sheet_name: str) -> pd.DataFrame:
    if not file_path.exists():
        raise FileNotFoundError(
            f"The file '{file_path.name}' was not found in {file_path.parent}."
        )

    df = pd.read_excel(file_path, sheet_name=sheet_name, decimal=",")

    missing_cols = {DATE_COLUMN, *ASSET_COLUMNS} - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], dayfirst=True, errors="coerce")
    df = df.dropna(subset=[DATE_COLUMN]).copy()
    df = df.sort_values(DATE_COLUMN)
    df = df.set_index(DATE_COLUMN)
    df = df[ASSET_COLUMNS].apply(pd.to_numeric, errors="coerce").dropna()

    if df.empty:
        raise ValueError("No valid observations found after cleaning the input data.")

    return df


def compute_log_returns(price_df: pd.DataFrame) -> pd.DataFrame:
    returns = 100.0 * np.log(price_df / price_df.shift(1))
    returns = returns.dropna()
    if returns.empty:
        raise ValueError("Log-return computation produced an empty DataFrame.")
    return returns


def descriptive_statistics(series: pd.Series) -> pd.DataFrame:
    jb_stat, jb_pvalue = jarque_bera(series)

    stats_df = pd.DataFrame(
        {
            "Metric": [
                "Observations",
                "Mean",
                "Median",
                "Min / Max",
                "Std. Dev.",
                "Skewness",
                "Exc. Kurtosis",
                "Jarque-Bera (p)",
                "Normality",
            ],
            "Value": [
                f"{int(series.shape[0]):,}",
                f"{series.mean():.4f}",
                f"{series.median():.4f}",
                f"{series.min():.4f} / {series.max():.4f}",
                f"{series.std(ddof=1):.4f}",
                f"{skew(series, bias=False):.4f}",
                f"{kurtosis(series, fisher=True, bias=False):.4f}",
                "< 0.0001" if jb_pvalue < 1e-4 else f"{jb_pvalue:.4f}",
                "Rejected" if jb_pvalue < 0.05 else "Not Rejected",
            ],
        }
    )

    return stats_df


def save_table_png(table_df: pd.DataFrame, title: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)

    table = ax.table(
        cellText=table_df.values,
        colLabels=table_df.columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.35)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_asset_time_series(
    asset_name: str,
    prices: pd.Series,
    returns: pd.Series,
    output_path: Path,
) -> None:
    mu = returns.mean()
    sigma = returns.std(ddof=1)

    fig, axes = plt.subplots(3, 2, figsize=(12, 14))
    fig.suptitle(f"Financial Analysis: {asset_name}", fontsize=14, fontweight="bold")

    # 1) Price history
    ax = axes[0, 0]
    ax.plot(prices.index, prices.values, color="navy", linewidth=1.1)
    ax.set_title(f"{asset_name} - Price History")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    for label in ax.get_xticklabels():
        label.set_rotation(45)
        label.set_ha("right")

    # 2) Log returns
    ax = axes[0, 1]
    ax.plot(returns.index, returns.values, color="navy", linewidth=0.65, alpha=0.9)
    ax.set_title(f"{asset_name} - Log Returns")
    ax.set_xlabel("Date")
    ax.set_ylabel("Returns %")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    for label in ax.get_xticklabels():
        label.set_rotation(45)
        label.set_ha("right")

    # 3) Distribution + normal fit
    ax = axes[1, 0]
    ax.hist(returns.values, bins=50, density=True, alpha=0.65, color="slateblue", edgecolor="white")
    x_grid = np.linspace(returns.min(), returns.max(), 500)
    ax.plot(x_grid, norm.pdf(x_grid, loc=mu, scale=sigma), color="firebrick", linewidth=1.6, label="Normal Dist")
    ax.set_title(f"{asset_name} - Distribution")
    ax.set_xlabel("Returns %")
    ax.set_ylabel("Density")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8)

    # 4) Q-Q plot
    ax = axes[1, 1]
    (osm, osr), (slope, intercept, _) = probplot(returns.values, dist="norm")
    ax.scatter(osm, osr, color="navy", s=10)
    ax.plot(osm, slope * osm + intercept, color="firebrick", linewidth=1.3)
    ax.set_title(f"{asset_name} - Q-Q Plot")
    ax.set_xlabel("Theoretical Quantiles")
    ax.set_ylabel("Sample Quantiles")
    ax.grid(True, linestyle=":", alpha=0.6)

    # 5) ACF
    plot_acf(returns.values, lags=MAX_LAGS, alpha=0.05, ax=axes[2, 0], zero=True)
    axes[2, 0].set_title(f"{asset_name} - ACF")
    axes[2, 0].set_xlabel("Lags")
    axes[2, 0].set_ylabel("Correlation")
    axes[2, 0].grid(True, linestyle=":", alpha=0.6)

    # 6) PACF
    plot_pacf(returns.values, lags=MAX_LAGS, alpha=0.05, ax=axes[2, 1], zero=True, method="ywm")
    axes[2, 1].set_title(f"{asset_name} - PACF")
    axes[2, 1].set_xlabel("Lags")
    axes[2, 1].set_ylabel("Correlation")
    axes[2, 1].grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_matrix_heatmap(
    matrix_df: pd.DataFrame,
    title: str,
    colorbar_label: str,
    output_path: Path,
    center: float | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        matrix_df,
        annot=True,
        fmt=".4f",
        cmap="coolwarm",
        linewidths=0.5,
        cbar_kws={"label": colorbar_label},
        center=center,
        ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print(f"--- 1. READING DATA: {DATA_FILE.name} ---")
    prices = load_data(DATA_FILE, SHEET_NAME)
    returns = compute_log_returns(prices)
    print(f"Price observations: {prices.shape[0]}")
    print(f"Return observations: {returns.shape[0]}")

    print("\n--- 2. GENERATING TIME-SERIES FIGURES AND TABLES ---")
    all_stats: List[pd.DataFrame] = []

    for asset in ASSET_COLUMNS:
        asset_prices = prices[asset]
        asset_returns = returns[asset]

        plot_asset_time_series(
            asset_name=asset,
            prices=asset_prices,
            returns=asset_returns,
            output_path=OUTPUT_DIR / f"ex2_time_series_{asset}.png",
        )

        stats_df = descriptive_statistics(asset_returns)
        stats_df.to_csv(OUTPUT_DIR / f"ex2_descriptive_statistics_{asset}.csv", index=False)
        save_table_png(
            stats_df,
            title=f"Descriptive Statistics: {asset.upper()}",
            output_path=OUTPUT_DIR / f"ex2_descriptive_statistics_{asset}.png",
        )

        stats_export = stats_df.copy()
        stats_export.insert(0, "Asset", asset)
        all_stats.append(stats_export)

    if all_stats:
        combined_stats = pd.concat(all_stats, ignore_index=True)
        combined_stats.to_csv(OUTPUT_DIR / "ex2_descriptive_statistics_all_assets.csv", index=False)

    print("\n--- 3. GENERATING STATIC CORRELATION/COVARIANCE MATRICES ---")
    corr_df = returns.corr()
    cov_df = returns.cov()

    corr_df.to_csv(OUTPUT_DIR / "ex2_correlation_matrix.csv")
    cov_df.to_csv(OUTPUT_DIR / "ex2_covariance_matrix.csv")

    plot_matrix_heatmap(
        matrix_df=corr_df,
        title="Asset Correlation Matrix",
        colorbar_label="Correlation Coefficient",
        output_path=OUTPUT_DIR / "ex2_correlation_matrix_heatmap.png",
        center=0.0,
    )
    plot_matrix_heatmap(
        matrix_df=cov_df,
        title="Asset Covariance Matrix",
        colorbar_label="Covariance",
        output_path=OUTPUT_DIR / "ex2_covariance_matrix_heatmap.png",
        center=None,
    )

    print("\n--- COMPLETED ---")
    print(f"Outputs saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
