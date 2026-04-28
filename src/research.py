from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .black_scholes import black_scholes_price, implied_volatility_from_price
from .data_sources import get_historical_volatility, get_option_chain, get_risk_free_rate, get_spot_price
from .monte_carlo import monte_carlo_option_price, simulate_gbm_paths
from .animations import animate_models_evolution


@dataclass(frozen=True)
class ResearchConfig:
    ticker: str = "AAPL"
    option_type: str = "call"
    expiry: str | None = None
    lookback_days: int = 252
    min_days_to_expiry: int = 20
    strikes_window_pct: float = 0.25
    max_contracts: int = 15
    mc_paths: int = 200_000
    seed: int = 42
    output_dir: str = "outputs"


def _time_to_maturity_in_years(expiry: str) -> float:
    today = dt.date.today()
    expiry_date = dt.datetime.strptime(expiry, "%Y-%m-%d").date()
    days = max((expiry_date - today).days, 1)
    return days / 365.0


def _filter_contracts(
    options_df: pd.DataFrame,
    spot: float,
    strikes_window_pct: float,
    max_contracts: int,
) -> pd.DataFrame:
    lower = spot * (1.0 - strikes_window_pct)
    upper = spot * (1.0 + strikes_window_pct)

    filtered = options_df[(options_df["strike"] >= lower) & (options_df["strike"] <= upper)].copy()
    if filtered.empty:
        filtered = options_df.copy()

    if "volume" not in filtered:
        filtered["volume"] = 0

    filtered["distanceToSpot"] = (filtered["strike"] - spot).abs()
    filtered = filtered.sort_values(by=["distanceToSpot", "volume"], ascending=[True, False])
    filtered = filtered.head(max_contracts).sort_values("strike")
    return filtered.reset_index(drop=True)


def _safe_pct_error(model_price: float, market_price: float) -> float:
    if market_price <= 0:
        return float("nan")
    return abs(model_price - market_price) / market_price * 100.0


def _compute_summary(df: pd.DataFrame) -> dict[str, float]:
    summary = {
        "contracts": float(len(df)),
        "mean_abs_error_bs_hist": float(df["abs_error_bs_hist"].mean()),
        "mean_abs_error_mc_hist": float(df["abs_error_mc_hist"].mean()),
        "mape_bs_hist": float(df["pct_error_bs_hist"].mean()),
        "mape_mc_hist": float(df["pct_error_mc_hist"].mean()),
        "mean_abs_error_bs_iv": float(df["abs_error_bs_iv"].mean(skipna=True)),
        "mean_abs_error_mc_iv": float(df["abs_error_mc_iv"].mean(skipna=True)),
    }
    return summary


def _save_price_plot(df: pd.DataFrame, ticker: str, option_type: str, expiry: str, output_path: Path) -> None:
    plt.style.use("tableau-colorblind10")
    fig, ax = plt.subplots(figsize=(11, 6))

    ax.plot(df["strike"], df["market_price"], marker="o", linewidth=2.2, label="Market Price")
    ax.plot(df["strike"], df["bs_price_histvol"], marker="s", linewidth=1.8, label="Black-Scholes (Hist Vol)")
    ax.plot(df["strike"], df["mc_price_histvol"], marker="^", linewidth=1.8, label="Monte Carlo (Hist Vol)")

    ax.fill_between(
        df["strike"],
        df["mc_ci_low_histvol"],
        df["mc_ci_high_histvol"],
        alpha=0.2,
        label="Monte Carlo 95% CI",
    )

    ax.set_title(f"{ticker.upper()} {option_type.capitalize()} Pricing vs Market (Expiry {expiry})", pad=12)
    ax.set_xlabel("Strike")
    ax.set_ylabel("Option Price")
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _save_error_plot(df: pd.DataFrame, ticker: str, option_type: str, expiry: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    width = 0.35
    x = np.arange(len(df))

    ax.bar(x - width / 2, df["abs_error_bs_hist"], width=width, label="BS Abs Error")
    ax.bar(x + width / 2, df["abs_error_mc_hist"], width=width, label="MC Abs Error")

    ax.set_title(f"Absolute Pricing Error by Strike ({ticker.upper()} {option_type.capitalize()}, {expiry})", pad=12)
    ax.set_xlabel("Strike")
    ax.set_ylabel("Absolute Error")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{strike:.0f}" for strike in df["strike"]], rotation=45)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _save_paths_plot(
    spot: float,
    rate: float,
    volatility: float,
    time_to_maturity: float,
    ticker: str,
    output_path: Path,
    seed: int,
) -> None:
    paths = simulate_gbm_paths(
        spot=spot,
        rate=rate,
        volatility=volatility,
        time_to_maturity=time_to_maturity,
        n_steps=126,
        n_paths=60,
        seed=seed,
    )

    terminal = paths[-1, :]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    axes[0].plot(paths[:, :25], linewidth=1.0, alpha=0.8)
    axes[0].set_title(f"GBM Monte Carlo Paths ({ticker.upper()})")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Simulated Price")
    axes[0].grid(alpha=0.25)

    axes[1].hist(terminal, bins=20, alpha=0.9)
    axes[1].set_title("Terminal Price Distribution")
    axes[1].set_xlabel("Simulated Terminal Price")
    axes[1].set_ylabel("Frequency")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _build_research_markdown(
    ticker: str,
    option_type: str,
    expiry: str,
    spot: float,
    risk_free_rate: float,
    rate_source: str,
    historical_vol: float,
    summary: dict[str, float],
    top_rows: pd.DataFrame,
) -> str:
    mape_bs = summary["mape_bs_hist"]
    mape_mc = summary["mape_mc_hist"]
    winner = "Monte Carlo" if mape_mc < mape_bs else "Black-Scholes"

    top_lines = []
    for row in top_rows.itertuples(index=False):
        top_lines.append(
            f"- Strike {row.strike:.2f}: Market {row.market_price:.3f} | BS {row.bs_price_histvol:.3f} | MC {row.mc_price_histvol:.3f}"
        )

    top_block = "\n".join(top_lines)

    return f"""# Research Report: {ticker.upper()} Options ({option_type.capitalize()})

## Study Setup
- Underlying: {ticker.upper()} (spot {spot:.2f})
- Expiry analyzed: {expiry}
- Contracts analyzed: {int(summary['contracts'])}
- Risk-free rate: {risk_free_rate:.4%} ({rate_source})
- Historical volatility used: {historical_vol:.2%}

## Quant Summary
- Black-Scholes MAPE (hist vol): {mape_bs:.2f}%
- Monte Carlo MAPE (hist vol): {mape_mc:.2f}%
- Mean absolute error (BS, hist vol): {summary['mean_abs_error_bs_hist']:.4f}
- Mean absolute error (MC, hist vol): {summary['mean_abs_error_mc_hist']:.4f}
- Better performer on this slice: {winner}

## Notable Contracts
{top_block}
## Notes
- This report compares model prices to listed market prices for the selected expiry.
- Differences can reflect volatility regime shifts, bid-ask noise, or liquidity constraints.

## Discussion Prompts
- Which model appears more stable across strikes for this expiry?
- How sensitive are the results to the volatility input?
"""


def run_research(config: ResearchConfig) -> dict[str, Path]:
    option_type = config.option_type.lower().strip()
    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'.")

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ticker = config.ticker.upper().strip()
    spot = get_spot_price(ticker)
    hist_vol = get_historical_volatility(ticker, lookback_days=config.lookback_days)
    risk_free_rate, rate_source = get_risk_free_rate()

    selected_expiry, options_df = get_option_chain(
        ticker=ticker,
        option_type=option_type,
        expiry=config.expiry,
        min_days_to_expiry=config.min_days_to_expiry,
    )

    slice_df = _filter_contracts(
        options_df=options_df,
        spot=spot,
        strikes_window_pct=config.strikes_window_pct,
        max_contracts=config.max_contracts,
    )

    time_to_maturity = _time_to_maturity_in_years(selected_expiry)

    rows: list[dict[str, float]] = []
    for idx, row in enumerate(slice_df.itertuples(index=False)):
        strike = float(row.strike)
        market_price = float(row.marketPrice)
        bid = float(getattr(row, "bid", np.nan))
        ask = float(getattr(row, "ask", np.nan))
        last_price = float(getattr(row, "lastPrice", np.nan))
        volume = float(getattr(row, "volume", 0.0))
        open_interest = float(getattr(row, "openInterest", 0.0))
        chain_iv = float(getattr(row, "impliedVolatility", np.nan))

        bs_hist = black_scholes_price(
            spot=spot,
            strike=strike,
            rate=risk_free_rate,
            volatility=hist_vol,
            time_to_maturity=time_to_maturity,
            option_type=option_type,
        )

        mc_hist = monte_carlo_option_price(
            spot=spot,
            strike=strike,
            rate=risk_free_rate,
            volatility=hist_vol,
            time_to_maturity=time_to_maturity,
            option_type=option_type,
            n_paths=config.mc_paths,
            seed=config.seed + idx,
            antithetic=True,
        )

        implied_vol_solved = implied_volatility_from_price(
            market_price=market_price,
            spot=spot,
            strike=strike,
            rate=risk_free_rate,
            time_to_maturity=time_to_maturity,
            option_type=option_type,
        )

        if np.isfinite(chain_iv) and chain_iv > 0:
            implied_vol_used = chain_iv
        else:
            implied_vol_used = implied_vol_solved

        if np.isfinite(implied_vol_used) and implied_vol_used > 0:
            bs_iv = black_scholes_price(
                spot=spot,
                strike=strike,
                rate=risk_free_rate,
                volatility=implied_vol_used,
                time_to_maturity=time_to_maturity,
                option_type=option_type,
            )
            mc_iv = monte_carlo_option_price(
                spot=spot,
                strike=strike,
                rate=risk_free_rate,
                volatility=implied_vol_used,
                time_to_maturity=time_to_maturity,
                option_type=option_type,
                n_paths=config.mc_paths,
                seed=config.seed + 10_000 + idx,
                antithetic=True,
            ).price
        else:
            bs_iv = float("nan")
            mc_iv = float("nan")

        rows.append(
            {
                "ticker": ticker,
                "option_type": option_type,
                "spot": spot,
                "risk_free_rate": risk_free_rate,
                "historical_vol": hist_vol,
                "time_to_maturity": time_to_maturity,
                "expiry": selected_expiry,
                "strike": strike,
                "market_price": market_price,
                "bid": bid,
                "ask": ask,
                "last_price": last_price,
                "volume": volume,
                "open_interest": open_interest,
                "implied_vol_chain": chain_iv,
                "implied_vol_solved": implied_vol_solved,
                "implied_vol_used": implied_vol_used,
                "bs_price_histvol": bs_hist,
                "mc_price_histvol": mc_hist.price,
                "mc_ci_low_histvol": mc_hist.ci_low,
                "mc_ci_high_histvol": mc_hist.ci_high,
                "bs_price_iv": bs_iv,
                "mc_price_iv": mc_iv,
                "abs_error_bs_hist": abs(bs_hist - market_price),
                "abs_error_mc_hist": abs(mc_hist.price - market_price),
                "pct_error_bs_hist": _safe_pct_error(bs_hist, market_price),
                "pct_error_mc_hist": _safe_pct_error(mc_hist.price, market_price),
                "abs_error_bs_iv": abs(bs_iv - market_price) if np.isfinite(bs_iv) else float("nan"),
                "abs_error_mc_iv": abs(mc_iv - market_price) if np.isfinite(mc_iv) else float("nan"),
            }
        )

    result_df = pd.DataFrame(rows).sort_values("strike").reset_index(drop=True)
    summary = _compute_summary(result_df)

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = f"{ticker}_{option_type}_{selected_expiry}_{timestamp}".replace("-", "")

    csv_path = output_dir / f"pricing_table_{slug}.csv"
    price_plot_path = output_dir / f"price_comparison_{slug}.png"
    error_plot_path = output_dir / f"error_comparison_{slug}.png"
    path_plot_path = output_dir / f"monte_carlo_paths_{slug}.png"
    report_path = output_dir / f"research_pack_{slug}.md"

    result_df.to_csv(csv_path, index=False)
    _save_price_plot(result_df, ticker=ticker, option_type=option_type, expiry=selected_expiry, output_path=price_plot_path)
    _save_error_plot(result_df, ticker=ticker, option_type=option_type, expiry=selected_expiry, output_path=error_plot_path)
    _save_paths_plot(
        spot=spot,
        rate=risk_free_rate,
        volatility=hist_vol,
        time_to_maturity=time_to_maturity,
        ticker=ticker,
        output_path=path_plot_path,
        seed=config.seed,
    )

    # Create an animated GIF showing model evolution vs market
    try:
        animation_path = output_dir / f"animation_{slug}.gif"
        animate_models_evolution(
            spot=spot,
            rate=risk_free_rate,
            volatility=hist_vol,
            time_to_maturity=time_to_maturity,
            ticker=ticker,
            strikes=result_df["strike"].values,
            market_prices=result_df["market_price"].values,
            option_type=option_type,
            output_path=animation_path,
            n_frames=60,
            mc_paths_per_frame=min(80000, max(2000, config.mc_paths // 2)),
            seed=config.seed,
            n_plot_paths=200,
            fps=10,
        )
    except Exception as e:
        animation_path = None
        print(f"Animation generation failed: {e}")

    top_rows = result_df.sort_values("abs_error_bs_hist", ascending=False).head(5)
    report_text = _build_research_markdown(
        ticker=ticker,
        option_type=option_type,
        expiry=selected_expiry,
        spot=spot,
        risk_free_rate=risk_free_rate,
        rate_source=rate_source,
        historical_vol=hist_vol,
        summary=summary,
        top_rows=top_rows,
    )
    report_path.write_text(report_text)

    artifacts = {
        "table": csv_path,
        "price_plot": price_plot_path,
        "error_plot": error_plot_path,
        "mc_paths_plot": path_plot_path,
        "research_pack": report_path,
    }
    if animation_path is not None:
        artifacts["animation"] = animation_path

    return artifacts
