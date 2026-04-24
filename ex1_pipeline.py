from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import warnings

warnings.filterwarnings("ignore")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats
from statsmodels.graphics.gofplots import qqplot
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.arima.model import ARIMA


OUTPUT_DIR = Path("/Users/marcoguidi/Desktop/Econometrics_Bacchiocchi/guidi_marco_ex1_analysis")
DATA_FILE = Path("/Users/marcoguidi/Downloads/Guidi_Marco.xlsx")
SHEET_NAME = "Foglio1"


@dataclass
class SelectionArtifacts:
    df: pd.DataFrame
    returns: pd.Series
    garch_df: pd.DataFrame
    fits: dict
    best_row: pd.Series
    best_result: object
    arma_df: pd.DataFrame


def ensure_output_dir() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR


def load_ex1_data() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_excel(DATA_FILE, sheet_name=SHEET_NAME)
    df.columns = ["Date", "LogPrice"]
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    returns = 100 * df["LogPrice"].astype(float).diff().dropna()
    ret_dates = df.loc[returns.index, "Date"]
    r = pd.Series(returns.values, index=ret_dates, name="return_pct")
    return df, r


def dataset_info_table(df: pd.DataFrame, returns: pd.Series) -> pd.DataFrame:
    info = [
        ("log-price observations", int(df.shape[0])),
        ("return observations", int(returns.shape[0])),
        ("start date", str(df["Date"].min().date())),
        ("end date", str(df["Date"].max().date())),
        ("missing dates", int(df["Date"].isna().sum())),
        ("duplicate dates", int(df["Date"].duplicated().sum())),
        ("log-price minimum", float(df["LogPrice"].min())),
        ("log-price maximum", float(df["LogPrice"].max())),
        ("log-price mean", float(df["LogPrice"].mean())),
        ("log-price standard deviation", float(df["LogPrice"].std(ddof=1))),
    ]
    return pd.DataFrame(info, columns=["metric", "value"])


def preliminary_statistics_table(returns: pd.Series) -> pd.DataFrame:
    jb_stat, jb_pvalue = stats.jarque_bera(returns)
    table = [
        ("Observations", int(returns.shape[0])),
        ("Mean", float(returns.mean())),
        ("Median", float(returns.median())),
        ("Min", float(returns.min())),
        ("Max", float(returns.max())),
        ("Variance", float(returns.var(ddof=1))),
        ("Stdev", float(returns.std(ddof=1))),
        ("Skewness", float(stats.skew(returns, bias=False))),
        ("Exc. Kurtosis", float(stats.kurtosis(returns, fisher=True, bias=False))),
        ("Jarque-Bera", float(jb_stat)),
        ("Jarque-Bera (p-value)", float(jb_pvalue)),
        ("Normality test", "Rejected H0: Non Normal distribution" if jb_pvalue < 0.05 else "Do not reject H0"),
    ]
    return pd.DataFrame(table, columns=["metric", "value"])


def preliminary_tests_table(returns: pd.Series) -> pd.DataFrame:
    lb_ret = acorr_ljungbox(returns, lags=[10, 20], return_df=True)
    lb_sq = acorr_ljungbox(returns**2, lags=[10, 20], return_df=True)
    arch_lm = het_arch(returns, nlags=20)
    rows = [
        ("Ljung-Box returns", 10, float(lb_ret.loc[10, "lb_stat"]), float(lb_ret.loc[10, "lb_pvalue"])),
        ("Ljung-Box returns", 20, float(lb_ret.loc[20, "lb_stat"]), float(lb_ret.loc[20, "lb_pvalue"])),
        ("Ljung-Box squared returns", 10, float(lb_sq.loc[10, "lb_stat"]), float(lb_sq.loc[10, "lb_pvalue"])),
        ("Ljung-Box squared returns", 20, float(lb_sq.loc[20, "lb_stat"]), float(lb_sq.loc[20, "lb_pvalue"])),
        ("ARCH-LM returns", 20, float(arch_lm[0]), float(arch_lm[1])),
    ]
    return pd.DataFrame(rows, columns=["test", "lag", "statistic", "pvalue"])


def fit_arma_candidates(returns: pd.Series) -> pd.DataFrame:
    rows = []
    for p in range(0, 4):
        for q in range(0, 4):
            try:
                result = ARIMA(returns, order=(p, 0, q), trend="c").fit()
                rows.append(
                    {
                        "p": p,
                        "q": q,
                        "aic": float(result.aic),
                        "bic": float(result.bic),
                        "hqic": float(result.hqic),
                        "llf": float(result.llf),
                        "converged": bool(getattr(result, "mle_retvals", {}).get("converged", True)),
                    }
                )
            except Exception:
                continue
    return pd.DataFrame(rows).sort_values(["bic", "aic"]).reset_index(drop=True)


def fit_garch_candidates(returns: pd.Series) -> tuple[pd.DataFrame, dict]:
    order_pairs = [(1, 1), (1, 2), (2, 1), (2, 2), (1, 3), (3, 1)]
    family_specs = [
        ("GARCH", "GARCH", 0),
        ("GJR-GARCH", "GARCH", 1),
        ("EGARCH", "EGARCH", 1),
        ("APARCH", "APARCH", 1),
    ]
    dists = ["normal", "t", "skewt"]
    rows = []
    fits = {}

    for family_label, vol, o in family_specs:
        for p, q in order_pairs:
            for dist in dists:
                spec_name = f"{family_label}({p},{q})-{dist}"
                try:
                    result = arch_model(
                        returns,
                        mean="Constant",
                        vol=vol,
                        p=p,
                        o=o,
                        q=q,
                        dist=dist,
                        rescale=False,
                    ).fit(disp="off", show_warning=False)
                    row = {
                        "spec": spec_name,
                        "family": family_label,
                        "vol": vol,
                        "p": p,
                        "o": o,
                        "q": q,
                        "dist": dist,
                        "loglik": float(result.loglikelihood),
                        "aic": float(result.aic),
                        "bic": float(result.bic),
                        "convergence_flag": int(getattr(result.optimization_result, "status", 0)),
                    }
                    for key, value in result.params.items():
                        row[key] = float(value)
                    rows.append(row)
                    fits[spec_name] = result
                except Exception:
                    continue

    garch_df = pd.DataFrame(rows)
    parameter_columns = [
        "mu",
        "omega",
        "alpha[1]",
        "beta[1]",
        "nu",
        "eta",
        "lambda",
        "beta[2]",
        "alpha[2]",
        "beta[3]",
        "alpha[3]",
        "gamma[1]",
        "delta",
    ]
    n_obs = len(returns)
    garch_df["k"] = garch_df[parameter_columns].notna().sum(axis=1)
    garch_df["hqic"] = -2 * garch_df["loglik"] + 2 * garch_df["k"] * np.log(np.log(n_obs))
    garch_df = garch_df.sort_values(["bic", "aic"]).reset_index(drop=True)
    return garch_df, fits


def representative_model_specs(garch_df: pd.DataFrame) -> list[dict]:
    selectors = [
        ("GARCH-t", ("GARCH", "t")),
        ("GARCH-Skew-t", ("GARCH", "skewt")),
        ("EGARCH-t", ("EGARCH", "t")),
        ("APARCH-t", ("APARCH", "t")),
        ("GJR-GARCH-t", ("GJR-GARCH", "t")),
    ]
    rows = []
    for label, (family, dist) in selectors:
        subset = garch_df[(garch_df["family"] == family) & (garch_df["dist"] == dist)]
        if not subset.empty:
            best = subset.sort_values(["bic", "aic"]).iloc[0].copy()
            best["comparison_label"] = label
            rows.append(best)
    return rows


def top_models_summary_table(representative_rows: list[dict], fits: dict) -> pd.DataFrame:
    entries = []
    for row in representative_rows:
        result = fits[row["spec"]]
        entry = {
            "comparison_label": row["comparison_label"],
            "spec": row["spec"],
            "mean_model": "Constant Mean",
            "distribution": row["dist"],
            "loglik": float(result.loglikelihood),
            "aic": float(result.aic),
            "bic": float(result.bic),
            "hqic": float(row["hqic"]),
        }
        for parameter in ["mu", "omega", "alpha[1]", "beta[1]", "gamma[1]", "delta", "nu", "eta", "lambda"]:
            if parameter in result.params.index:
                safe_name = parameter.replace("[", "_").replace("]", "")
                entry[f"{safe_name}_coef"] = float(result.params[parameter])
                entry[f"{safe_name}_se"] = float(result.std_err[parameter])
                entry[f"{safe_name}_pvalue"] = float(result.pvalues[parameter])
        entries.append(entry)
    return pd.DataFrame(entries)


def best_model_table(result: object, best_row: pd.Series) -> pd.DataFrame:
    rows = []
    for parameter in result.params.index:
        rows.append(
            {
                "variable": parameter,
                "coefficient": float(result.params[parameter]),
                "std_error": float(result.std_err[parameter]),
                "t_statistic": float(result.tvalues[parameter]),
                "prob": float(result.pvalues[parameter]),
            }
        )
    rows.extend(
        [
            {"variable": "log_likelihood", "coefficient": float(result.loglikelihood), "std_error": np.nan, "t_statistic": np.nan, "prob": np.nan},
            {"variable": "AIC", "coefficient": float(result.aic), "std_error": np.nan, "t_statistic": np.nan, "prob": np.nan},
            {"variable": "BIC", "coefficient": float(result.bic), "std_error": np.nan, "t_statistic": np.nan, "prob": np.nan},
            {"variable": "HQIC", "coefficient": float(best_row["hqic"]), "std_error": np.nan, "t_statistic": np.nan, "prob": np.nan},
            {"variable": "distribution", "coefficient": best_row["dist"], "std_error": np.nan, "t_statistic": np.nan, "prob": np.nan},
        ]
    )
    return pd.DataFrame(rows)

def significance_stars(p: float) -> str:
    if pd.isna(p):
        return ""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def best_model_params_table(result: object) -> pd.DataFrame:
    rows = []
    for parameter in result.params.index:
        pval = float(result.pvalues[parameter])
        rows.append(
            {
                "variable": parameter,
                "coefficient": float(result.params[parameter]),
                "std_error": float(result.std_err[parameter]),
                "t_statistic": float(result.tvalues[parameter]),
                "pvalue": pval,
                "stars": significance_stars(pval),
            }
        )
    return pd.DataFrame(rows)


def formatted_forecast_table(forecast_df: pd.DataFrame) -> pd.DataFrame:
    out = forecast_df.copy()
    out["volatility_forecast_pct"] = out["volatility_forecast"].round(2)
    return out[["date", "volatility_forecast_pct"]].rename(
        columns={"date": "Date", "volatility_forecast_pct": "Volatility Forecast (%)"}
    )


def residual_diagnostics_table(returns: pd.Series, z_t: pd.Series) -> pd.DataFrame:
    lb_ret = acorr_ljungbox(returns, lags=[10, 20], return_df=True)
    lb_sq = acorr_ljungbox(returns**2, lags=[10, 20], return_df=True)
    lb_z = acorr_ljungbox(z_t, lags=[10, 20], return_df=True)
    lb_z_sq = acorr_ljungbox(z_t**2, lags=[10, 20], return_df=True)

    jb_ret = stats.jarque_bera(returns)
    jb_z = stats.jarque_bera(z_t)
    arch_ret = het_arch(returns, nlags=20)
    arch_z = het_arch(z_t, nlags=20)

    rows = [
        ("returns", "Jarque-Bera", np.nan, float(jb_ret.statistic), float(jb_ret.pvalue)),
        ("returns", "Ljung-Box", 10, float(lb_ret.loc[10, "lb_stat"]), float(lb_ret.loc[10, "lb_pvalue"])),
        ("returns", "Ljung-Box", 20, float(lb_ret.loc[20, "lb_stat"]), float(lb_ret.loc[20, "lb_pvalue"])),
        ("returns", "ARCH-LM", 20, float(arch_ret[0]), float(arch_ret[1])),
        ("returns^2", "Ljung-Box", 10, float(lb_sq.loc[10, "lb_stat"]), float(lb_sq.loc[10, "lb_pvalue"])),
        ("returns^2", "Ljung-Box", 20, float(lb_sq.loc[20, "lb_stat"]), float(lb_sq.loc[20, "lb_pvalue"])),
        ("z_t", "Jarque-Bera", np.nan, float(jb_z.statistic), float(jb_z.pvalue)),
        ("z_t", "Ljung-Box", 10, float(lb_z.loc[10, "lb_stat"]), float(lb_z.loc[10, "lb_pvalue"])),
        ("z_t", "Ljung-Box", 20, float(lb_z.loc[20, "lb_stat"]), float(lb_z.loc[20, "lb_pvalue"])),
        ("z_t", "ARCH-LM", 20, float(arch_z[0]), float(arch_z[1])),
        ("z_t^2", "Ljung-Box", 10, float(lb_z_sq.loc[10, "lb_stat"]), float(lb_z_sq.loc[10, "lb_pvalue"])),
        ("z_t^2", "Ljung-Box", 20, float(lb_z_sq.loc[20, "lb_stat"]), float(lb_z_sq.loc[20, "lb_pvalue"])),
    ]
    return pd.DataFrame(rows, columns=["series", "test", "lag", "statistic", "pvalue"])


def model_highlights_table(result: object) -> pd.DataFrame:
    persistence = float(
        sum(
            result.params[name]
            for name in ["alpha[1]", "alpha[2]", "alpha[3]", "beta[1]", "beta[2]", "beta[3]"]
            if name in result.params.index
        )
    )
    half_life = math.log(0.5) / math.log(persistence) if 0 < persistence < 1 else np.nan
    tail_parameter = np.nan
    for name in ["nu", "eta"]:
        if name in result.params.index:
            tail_parameter = float(result.params[name])
            break
    skew_parameter = float(result.params["lambda"]) if "lambda" in result.params.index else np.nan
    leverage_parameter = float(result.params["gamma[1]"]) if "gamma[1]" in result.params.index else np.nan
    rows = [
        ("selected model", ""),
        ("persistence alpha+beta", persistence),
        ("half-life (trading days)", half_life),
        ("tail parameter", tail_parameter),
        ("skew parameter", skew_parameter),
        ("leverage parameter", leverage_parameter),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])

def best_model_narrative(best_row: pd.Series, result: object, arma_df: pd.DataFrame) -> str:
    mu = float(result.params["mu"]) if "mu" in result.params.index else np.nan
    mu_p = float(result.pvalues["mu"]) if "mu" in result.pvalues.index else np.nan
    alpha = float(result.params["alpha[1]"]) if "alpha[1]" in result.params.index else np.nan
    beta = float(result.params["beta[1]"]) if "beta[1]" in result.params.index else np.nan
    omega = float(result.params["omega"]) if "omega" in result.params.index else np.nan
    persistence = alpha + beta if pd.notna(alpha) and pd.notna(beta) else np.nan

    tail_name = None
    tail_val = np.nan
    tail_p = np.nan
    for nm in ["nu", "eta"]:
        if nm in result.params.index:
            tail_name = nm
            tail_val = float(result.params[nm])
            tail_p = float(result.pvalues[nm])
            break

    leverage_val = float(result.params["gamma[1]"]) if "gamma[1]" in result.params.index else np.nan
    leverage_p = float(result.pvalues["gamma[1]"]) if "gamma[1]" in result.pvalues.index else np.nan
    skew_val = float(result.params["lambda"]) if "lambda" in result.params.index else np.nan
    skew_p = float(result.pvalues["lambda"]) if "lambda" in result.pvalues.index else np.nan

    arma_best = arma_df.sort_values(["bic", "aic"]).iloc[0]
    mean_choice = f"ARMA({int(arma_best['p'])},{int(arma_best['q'])})"

    lines = []
    lines.append("UNIVARIATE VOLATILITY MODELLING")
    lines.append("")
    lines.append("The original series of log-prices was transformed into log-returns, scaled by 100, to obtain a weakly stationary series suitable for conditional volatility modelling.")
    lines.append("For the mean equation, the pipeline estimates ARMA candidates and compares them by information criteria.")
    lines.append(f"The best ARMA specification by BIC is {mean_choice}.")
    lines.append(f"For the variance equation, 72 candidate models are estimated by combining GARCH, GJR-GARCH, EGARCH and APARCH families with Normal, Student-t and Skew-t errors.")
    lines.append(f"The selected volatility model by BIC is {best_row['spec']}.")
    lines.append("")
    if pd.notna(mu):
        lines.append(f"The estimated mean parameter mu is {mu:.4f} with p-value {mu_p:.4f}.")
    if pd.notna(alpha):
        lines.append(f"The ARCH parameter alpha[1] = {alpha:.4f} measures the short-run reaction of volatility to new shocks.")
    if pd.notna(beta):
        lines.append(f"The GARCH parameter beta[1] = {beta:.4f} captures volatility persistence.")
    if pd.notna(persistence):
        stationarity = "The process is stationary and mean-reverting." if persistence < 1 else "The process is not covariance-stationary."
        lines.append(f"The persistence alpha[1] + beta[1] = {persistence:.4f}. {stationarity}")
    if tail_name is not None:
        lines.append(f"The distributional shape parameter {tail_name} = {tail_val:.4f} (p-value {tail_p:.4f}) supports the presence of heavy tails.")
    if pd.notna(leverage_val):
        lines.append(f"The leverage parameter gamma[1] = {leverage_val:.4f} with p-value {leverage_p:.4f}.")
    if pd.notna(skew_val):
        lines.append(f"The skewness parameter lambda = {skew_val:.4f} with p-value {skew_p:.4f}.")
    lines.append("")
    lines.append("Overall, the evidence supports time-varying volatility, volatility clustering and, when the tail parameter is significant, fat tails in the conditional distribution.")
    return "\n".join(lines)


def forecast_table(result: object, last_date: pd.Timestamp) -> pd.DataFrame:
    forecast = result.forecast(horizon=5, reindex=False)
    variance = forecast.variance.iloc[-1].values
    volatility = np.sqrt(variance)
    dates = pd.bdate_range(start=last_date + pd.offsets.BDay(1), periods=5)
    return pd.DataFrame(
        {
            "date": dates.date.astype(str),
            "horizon": [1, 2, 3, 4, 5],
            "variance_forecast": variance,
            "volatility_forecast": volatility,
        }
    )


def selection_criteria_summary(arma_df: pd.DataFrame, garch_df: pd.DataFrame) -> pd.DataFrame:
    arma_conv = arma_df[arma_df["converged"] == True].copy()
    rows = []
    for criterion in ["aic", "bic", "hqic"]:
        if not arma_conv.empty:
            arma_best = arma_conv.sort_values([criterion, "bic", "aic"]).iloc[0]
            rows.append(
                {
                    "stage": "mean equation",
                    "criterion": criterion.upper(),
                    "winner": f"ARMA({int(arma_best['p'])},{int(arma_best['q'])})",
                    "value": float(arma_best[criterion]),
                }
            )
        garch_best = garch_df.sort_values([criterion, "bic", "aic"]).iloc[0]
        rows.append(
            {
                "stage": "volatility model",
                "criterion": criterion.upper(),
                "winner": str(garch_best["spec"]),
                "value": float(garch_best[criterion]),
            }
        )
    return pd.DataFrame(rows)


def representative_models_conditional_volatility_plot(df: pd.DataFrame, representative_rows: list[dict], fits: dict) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(14, 6))
    for row in representative_rows:
        result = fits[row["spec"]]
        cond_vol = pd.Series(result.conditional_volatility, index=df["Date"].iloc[1:])
        ax.plot(cond_vol.index, cond_vol, linewidth=1.2, label=row["comparison_label"])
    ax.set_title("Figure 7. Conditional Volatility Comparison of Benchmark Models")
    ax.set_xlabel("Date")
    ax.set_ylabel("Conditional volatility (%)")
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "ex1_best_models_comparison.png", dpi=180)
    plt.close(fig)


def _news_impact_curve_values(label: str, result: object, shocks: np.ndarray) -> np.ndarray:
    params = result.params
    alpha = float(params["alpha[1]"]) if "alpha[1]" in params.index else 0.0
    beta = float(params["beta[1]"]) if "beta[1]" in params.index else 0.0
    omega = float(params["omega"]) if "omega" in params.index else 0.0
    gamma = float(params["gamma[1]"]) if "gamma[1]" in params.index else 0.0
    delta = float(params["delta"]) if "delta" in params.index else 2.0

    if "EGARCH" in label:
        long_var = np.exp(omega / max(1e-12, 1 - beta))
        ez = np.sqrt(2 / np.pi)
        z = shocks / np.sqrt(long_var)
        log_h = omega + alpha * (np.abs(z) - ez) + gamma * z + beta * np.log(long_var)
        return np.exp(log_h)

    if "APARCH" in label:
        persistence = alpha + beta
        long_var = (omega / max(1e-12, 1 - persistence)) ** (2 / delta)
        powered = omega + alpha * (np.abs(shocks) - gamma * shocks) ** delta + beta * (long_var ** (delta / 2))
        return powered ** (2 / delta)

    persistence = alpha + beta
    long_var = omega / max(1e-12, 1 - persistence)
    if "GJR-GARCH" in label:
        return np.array(
            [
                omega + (alpha + gamma * (shock < 0)) * shock**2 + beta * long_var
                for shock in shocks
            ]
        )
    return omega + alpha * shocks**2 + beta * long_var


def news_impact_curve_plot(representative_rows: list[dict], fits: dict) -> None:
    shocks = np.linspace(-20, 20, 500)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(12, 7))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    for color, row in zip(colors, representative_rows):
        result = fits[row["spec"]]
        variances = _news_impact_curve_values(row["comparison_label"], result, shocks)
        ax.plot(shocks, variances, label=row["comparison_label"], color=color, linewidth=2)

    ax.axvline(0, color="black", linewidth=1, alpha=0.25)
    ax.set_xlim(-15, 15)
    ax.set_title("Figure 8. News Impact Curve of Benchmark Models")
    ax.set_xlabel(r"Lagged shock ($\epsilon_{t-1}$)")
    ax.set_ylabel(r"Conditional variance ($\sigma_t^2$)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "ex1_news_impact_curve.png", dpi=180)
    plt.close(fig)

def news_impact_curve_text(best_row: pd.Series, result: object) -> str:
    alpha = float(result.params["alpha[1]"]) if "alpha[1]" in result.params.index else np.nan
    gamma = float(result.params["gamma[1]"]) if "gamma[1]" in result.params.index else np.nan
    gamma_p = float(result.pvalues["gamma[1]"]) if "gamma[1]" in result.pvalues.index else np.nan

    lines = []
    lines.append("NEWS IMPACT CURVE")
    lines.append("")
    lines.append("The News Impact Curve describes how lagged shocks affect next-period conditional variance.")
    lines.append(f"For the selected model {best_row['spec']}, the curve summarizes the way new information is transmitted into volatility.")
    if pd.notna(alpha):
        lines.append(f"The curvature is mainly governed by the ARCH parameter alpha[1] = {alpha:.4f}, which captures the immediate response of volatility to shocks.")
    if "GJR-GARCH" in str(best_row["spec"]) or pd.notna(gamma):
        lines.append(f"The asymmetry parameter gamma[1] = {gamma:.4f} with p-value {gamma_p:.4f}.")
        if pd.notna(gamma_p) and gamma_p >= 0.05:
            lines.append("There is no statistically significant evidence of a leverage effect.")
        elif pd.notna(gamma_p):
            lines.append("There is statistically significant evidence of asymmetry in the response to positive and negative shocks.")
    else:
        lines.append("Since the selected model is symmetric, the News Impact Curve is symmetric with respect to shocks of the same magnitude.")
    lines.append("This evidence helps justify whether a symmetric or asymmetric volatility specification is appropriate.")
    return "\n".join(lines)


def preliminary_plots(df: pd.DataFrame, returns: pd.Series) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=False)
    axes[0].plot(df["Date"], df["LogPrice"], color="navy", linewidth=1)
    axes[0].set_title("Figure 1. Exercise 1 Time-Series Investigation")
    axes[0].set_ylabel("Log price")
    axes[1].plot(returns.index, returns, color="darkred", linewidth=0.8)
    axes[1].set_ylabel("Return (%)")
    axes[1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "ex1_logprice_returns.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(returns, bins=60, density=True, color="steelblue", alpha=0.75, edgecolor="black")
    x_grid = np.linspace(returns.min(), returns.max(), 400)
    mu = returns.mean()
    sigma = returns.std(ddof=1)
    axes[0].plot(x_grid, stats.norm.pdf(x_grid, mu, sigma), color="crimson", linewidth=2, label="Normal density")
    try:
        df_t, loc_t, scale_t = stats.t.fit(returns.values)
        axes[0].plot(x_grid, stats.t.pdf(x_grid, df_t, loc=loc_t, scale=scale_t), color="darkgreen", linewidth=2, label="Student-t density")
    except Exception:
        pass
    axes[0].set_title("Returns Histogram with Normal and Student-t Densities")
    axes[0].legend()
    qqplot(returns, line="s", ax=axes[1])
    axes[1].set_title("QQ Plot of Returns")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "ex1_hist_qq_returns.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    plot_acf(returns, lags=40, ax=axes[0], zero=False)
    axes[0].set_title("ACF of Returns")
    plot_acf(returns**2, lags=40, ax=axes[1], zero=False)
    axes[1].set_title("ACF of Squared Returns")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "ex1_acf_returns_squared.png", dpi=180)
    plt.close(fig)


def best_model_plots(df: pd.DataFrame, returns: pd.Series, result: object, forecast_df: pd.DataFrame) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    z_t = pd.Series(result.std_resid, index=returns.index).dropna()
    cond_vol = pd.Series(result.conditional_volatility, index=returns.index)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    axes[0].plot(returns.index, returns, color="grey", alpha=0.55, linewidth=0.8)
    axes[0].set_title(f"Figure 10. Returns vs Conditional Volatility ({result.model.volatility.name})")
    axes[0].set_ylabel("Return (%)")
    axes[1].plot(cond_vol.index, cond_vol, color="darkgreen", linewidth=1.1)
    axes[1].set_ylabel("Sigma_t")
    axes[1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "ex1_selected_model_volatility.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes[0, 0].hist(z_t, bins=50, density=True, color="tan", alpha=0.85, edgecolor="black")
    x_grid = np.linspace(z_t.min(), z_t.max(), 400)
    axes[0, 0].plot(x_grid, stats.norm.pdf(x_grid, 0, 1), color="crimson", linewidth=2, label="Normal")
    if "nu" in result.params.index:
        nu = float(result.params["nu"])
        scale = np.sqrt((nu - 2) / nu) if nu > 2 else 1.0
        axes[0, 0].plot(x_grid, stats.t.pdf(x_grid / scale, df=nu) / scale, color="darkblue", linewidth=2, label="Student-t")
    elif "eta" in result.params.index:
        nu = float(result.params["eta"])
        scale = np.sqrt((nu - 2) / nu) if nu > 2 else 1.0
        axes[0, 0].plot(x_grid, stats.t.pdf(x_grid / scale, df=nu) / scale, color="darkblue", linewidth=2, label="Skew-t proxy")
    axes[0, 0].set_title("Histogram of Standardized Residuals z_t")
    axes[0, 0].legend()
    qqplot(z_t, line="s", ax=axes[0, 1])
    axes[0, 1].set_title("QQ Plot of Standardized Residuals z_t")
    plot_acf(z_t, lags=40, ax=axes[1, 0], zero=False)
    axes[1, 0].set_title("ACF of z_t")
    plot_acf(z_t**2, lags=40, ax=axes[1, 1], zero=False)
    axes[1, 1].set_title("ACF of z_t^2")
    fig.suptitle("Figure 9. Best Model Diagnostics", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUTPUT_DIR / "ex1_best_model_diagnostics.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(cond_vol.iloc[-60:].index, cond_vol.iloc[-60:], color="darkblue", linewidth=1.5, label="Historical volatility (last 60 days)")
    forecast_dates = pd.to_datetime(forecast_df["date"])
    ax.plot(forecast_dates, forecast_df["volatility_forecast"], color="darkred", marker="o", linewidth=2, label="Forecast (5 business days)")
    ax.set_title("Figure 11. Best Model Static Forecast (5 Days Ahead)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Forecast volatility (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "ex1_5step_volatility_forecast.png", dpi=180)
    plt.close(fig)

def standardized_residuals_plot(returns: pd.Series, result: object) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    z_t = pd.Series(result.std_resid, index=returns.index).dropna()

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes[0, 0].plot(z_t.index, z_t, linewidth=0.8)
    axes[0, 0].set_title("Standardized residuals")
    axes[0, 1].hist(z_t, bins=50, density=True, edgecolor="black", alpha=0.8)
    axes[0, 1].set_title("Histogram of standardized residuals")
    qqplot(z_t, line="s", ax=axes[1, 0])
    axes[1, 0].set_title("QQ Plot of standardized residuals")
    plot_acf(z_t**2, lags=40, ax=axes[1, 1], zero=False)
    axes[1, 1].set_title("ACF of squared standardized residuals")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "ex1_standardized_residuals_diagnostics.png", dpi=180)
    plt.close(fig)


def summary_text(df: pd.DataFrame, returns: pd.Series, artifacts: SelectionArtifacts, top_models_df: pd.DataFrame, residual_df: pd.DataFrame, highlights_df: pd.DataFrame, forecast_df: pd.DataFrame) -> str:
    best_result = artifacts.best_result
    lines = [
        "DATASET INFO",
        dataset_info_table(df, returns).to_string(index=False),
        "",
        "PRELIMINARY STATISTICS",
        preliminary_statistics_table(returns).to_string(index=False),
        "",
        "PRELIMINARY TESTS",
        preliminary_tests_table(returns).to_string(index=False),
        "",
        "MEAN EQUATION SELECTION",
        artifacts.arma_df.head(10).to_string(index=False),
        "",
        "GARCH-TYPE GRID SEARCH",
        artifacts.garch_df.head(15).to_string(index=False),
        "",
        "SELECTION CRITERIA SUMMARY",
        selection_criteria_summary(artifacts.arma_df, artifacts.garch_df).to_string(index=False),
        "",
        "BENCHMARK MODELS SUMMARY",
        top_models_df.to_string(index=False),
        "",
        f"BEST MODEL BY BIC: {artifacts.best_row['spec']}",
        f"Best model log-likelihood: {best_result.loglikelihood}",
        f"Best model AIC: {best_result.aic}",
        f"Best model BIC: {best_result.bic}",
        f"Best model HQIC: {artifacts.best_row['hqic']}",
        "",
        "BEST MODEL HIGHLIGHTS",
        highlights_df.to_string(index=False),
        "",
        "RESIDUAL DIAGNOSTICS",
        residual_df.to_string(index=False),
                "",
        best_model_narrative(artifacts.best_row, best_result, artifacts.arma_df),
        "",
        news_impact_curve_text(artifacts.best_row, best_result),
        "",
        "FORMATTED 5-STEP FORECAST",
        formatted_forecast_table(forecast_df).to_string(index=False),
    ]
    return "\n".join(lines)

def page1_latex(best_row: pd.Series, result: object, forecast_df: pd.DataFrame) -> str:
    mu = float(result.params["mu"]) if "mu" in result.params.index else np.nan
    mu_p = float(result.pvalues["mu"]) if "mu" in result.pvalues.index else np.nan
    alpha = float(result.params["alpha[1]"]) if "alpha[1]" in result.params.index else np.nan
    beta = float(result.params["beta[1]"]) if "beta[1]" in result.params.index else np.nan
    persistence = alpha + beta if pd.notna(alpha) and pd.notna(beta) else np.nan

    tail_name = None
    tail_val = np.nan
    for nm in ["nu", "eta"]:
        if nm in result.params.index:
            tail_name = nm
            tail_val = float(result.params[nm])
            break

    one_step = float(forecast_df.iloc[0]["volatility_forecast"]) if not forecast_df.empty else np.nan

    return rf"""
\section*{{1 Univariate volatility modelling}}

The original time series of log-prices was transformed into log-returns, scaled by 100, in order to obtain a weakly stationary series suitable for GARCH modelling.

The selected model by BIC is \textbf{{{best_row['spec']}}}. The estimated mean parameter is $\mu = {mu:.4f}$ with p-value {mu_p:.4f}. The ARCH parameter is $\alpha_1 = {alpha:.4f}$, the GARCH parameter is $\beta_1 = {beta:.4f}$, and persistence is $\alpha_1 + \beta_1 = {persistence:.4f}$.

The value of persistence suggests {'a stationary and mean-reverting process' if pd.notna(persistence) and persistence < 1 else 'a non-stationary volatility process'}.

The distributional tail parameter ({tail_name}) is estimated at {tail_val:.4f}, supporting heavy tails when statistically significant.

The one-step-ahead forecasted volatility is {one_step:.2f}\%.
"""


def run_selection_workflow() -> SelectionArtifacts:
    ensure_output_dir()
    df, returns = load_ex1_data()

    dataset_info_table(df, returns).to_csv(OUTPUT_DIR / "ex1_dataset_info.csv", index=False)
    preliminary_statistics_table(returns).to_csv(OUTPUT_DIR / "ex1_preliminary_statistics.csv", index=False)
    preliminary_tests_table(returns).to_csv(OUTPUT_DIR / "ex1_preliminary_tests.csv", index=False)
    preliminary_plots(df, returns)

    arma_df = fit_arma_candidates(returns)
    arma_df.to_csv(OUTPUT_DIR / "ex1_arma_selection.csv", index=False)

    garch_df, fits = fit_garch_candidates(returns)
    garch_df.to_csv(OUTPUT_DIR / "ex1_garch_grid_search.csv", index=False)

    benchmark_rows = representative_model_specs(garch_df)
    benchmark_df = top_models_summary_table(benchmark_rows, fits)
    benchmark_df.to_csv(OUTPUT_DIR / "ex1_benchmark_models_summary.csv", index=False)
    garch_df.head(10).to_csv(OUTPUT_DIR / "ex1_top10_models_by_bic.csv", index=False)

    criteria_df = selection_criteria_summary(arma_df, garch_df)
    criteria_df.to_csv(OUTPUT_DIR / "ex1_selection_criteria_summary.csv", index=False)

    representative_models_conditional_volatility_plot(df, benchmark_rows, fits)

    best_row = garch_df.iloc[0].copy()
    best_result = fits[best_row["spec"]]
    return SelectionArtifacts(
        df=df,
        returns=returns,
        garch_df=garch_df,
        fits=fits,
        best_row=best_row,
        best_result=best_result,
        arma_df=arma_df,
    )


def run_estimation_workflow() -> SelectionArtifacts:
    artifacts = run_selection_workflow()
    df = artifacts.df
    returns = artifacts.returns
    best_result = artifacts.best_result
    best_row = artifacts.best_row

    best_table = best_model_table(best_result, best_row)
    best_table.to_csv(OUTPUT_DIR / "ex1_best_model_full_table.csv", index=False)

    best_params_df = best_model_params_table(best_result)
    best_params_df.to_csv(OUTPUT_DIR / "ex1_best_model_params.csv", index=False)

    z_t = pd.Series(best_result.std_resid, index=returns.index).dropna()
    residual_df = residual_diagnostics_table(returns, z_t)
    residual_df.to_csv(OUTPUT_DIR / "ex1_residual_diagnostics.csv", index=False)

    highlights_df = model_highlights_table(best_result)
    model_name = str(best_row["spec"])
    highlights_df.iloc[0, 1] = model_name
    highlights_df.to_csv(OUTPUT_DIR / "ex1_model_highlights.csv", index=False)

    forecast_df = forecast_table(best_result, df["Date"].iloc[-1])
    forecast_df.to_csv(OUTPUT_DIR / "ex1_5step_forecast.csv", index=False)

    best_model_plots(df, returns, best_result, forecast_df)

    standardized_residuals_plot(returns, best_result)

    benchmark_rows = representative_model_specs(artifacts.garch_df)
    benchmark_df = top_models_summary_table(benchmark_rows, artifacts.fits)
    summary = summary_text(df, returns, artifacts, benchmark_df, residual_df, highlights_df, forecast_df)
    (OUTPUT_DIR / "ex1_analysis_summary.txt").write_text(summary)
    latex_text = page1_latex(best_row, best_result, forecast_df)
    (OUTPUT_DIR / "ex1_page1_draft.tex").write_text(latex_text)
    return artifacts


def run_news_impact_curve_workflow() -> SelectionArtifacts:
    artifacts = run_selection_workflow()
    benchmark_rows = representative_model_specs(artifacts.garch_df)
    news_impact_curve_plot(benchmark_rows, artifacts.fits)
    return artifacts


def run_all_workflows() -> SelectionArtifacts:
    artifacts = run_estimation_workflow()
    benchmark_rows = representative_model_specs(artifacts.garch_df)
    news_impact_curve_plot(benchmark_rows, artifacts.fits)
    return artifacts

