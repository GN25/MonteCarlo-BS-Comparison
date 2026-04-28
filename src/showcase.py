from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .black_scholes import black_scholes_price
from .monte_carlo import monte_carlo_option_price, simulate_gbm_paths
from .data_sources import get_historical_prices_with_dates


@dataclass(frozen=True)
class ShowcaseStudy:
    ticker: str
    option_type: str
    csv_path: Path
    label: str | None = None


def _pick_top_strike(df: pd.DataFrame) -> pd.Series:
    if df.empty:
        raise ValueError("Cannot build showcase from an empty dataframe.")
    ranked = df.copy()
    ranked["gap"] = np.maximum(
        np.abs(ranked["bs_price_histvol"] - ranked["market_price"]),
        np.abs(ranked["mc_price_histvol"] - ranked["market_price"]),
    )
    return ranked.sort_values("gap", ascending=False).iloc[0]


def _frame_palette() -> dict[str, str]:
    return {
        "bg": "#070B18",
        "grid": "#22314D",
        "text": "#F4F7FB",
        "market": "#FF2DAA",
        "bs": "#00E5FF",
        "mc": "#FFD400",
        "paths": "#00FF9F",
        "spot": "#39FF14",
        "accent": "#B8FF6A",
    }


def _render_stock_frame(
    df: pd.DataFrame,
    study: ShowcaseStudy,
    frame_index: int,
    n_frames: int,
    output_dir: Path,
    seed: int,
    n_plot_paths: int,
    mc_paths_per_frame: int,
) -> np.ndarray:
    top_row = _pick_top_strike(df)
    ticker = study.ticker.upper()
    option_type = study.option_type.lower()
    colors = _frame_palette()

    spot = float(df["spot"].iloc[0])
    rate = float(df["risk_free_rate"].iloc[0])
    volatility = float(df["historical_vol"].iloc[0])
    time_to_maturity = float(df["time_to_maturity"].iloc[0])
    expiry = str(df["expiry"].iloc[0])

    paths = simulate_gbm_paths(
        spot=spot,
        rate=rate,
        volatility=volatility,
        time_to_maturity=time_to_maturity,
        n_steps=max(n_frames - 1, 2),
        n_paths=n_plot_paths,
        seed=seed,
    )

    strikes = df["strike"].to_numpy(dtype=float)
    market = df["market_price"].to_numpy(dtype=float)
    bs_hist = df["bs_price_histvol"].to_numpy(dtype=float)
    mc_hist = df["mc_price_histvol"].to_numpy(dtype=float)
    mc_low = df["mc_ci_low_histvol"].to_numpy(dtype=float)
    mc_high = df["mc_ci_high_histvol"].to_numpy(dtype=float)

    current_paths = paths[: frame_index + 1, :]
    current_mean_spot = float(np.mean(current_paths[-1]))
    remaining_time = max(time_to_maturity * (1.0 - frame_index / max(1, n_frames - 1)), 1e-6)

    bs_current = np.array([
        black_scholes_price(current_mean_spot, k, rate, volatility, remaining_time, option_type) for k in strikes
    ])
    mc_current = np.array([
        monte_carlo_option_price(
            spot=current_mean_spot,
            strike=k,
            rate=rate,
            volatility=volatility,
            time_to_maturity=remaining_time,
            option_type=option_type,
            n_paths=max(1000, mc_paths_per_frame),
            seed=seed + frame_index + int(k) % 1000,
            antithetic=True,
        ).price
        for k in strikes
    ])

    fig, (ax_paths, ax_prices) = plt.subplots(1, 2, figsize=(13.5, 7.0), facecolor=colors["bg"])
    for ax in (ax_paths, ax_prices):
        ax.set_facecolor(colors["bg"])

    # Fetch full historical price series for backtesting
    hist_realized_path = None
    try:
        days_back = max(int(time_to_maturity * 252), 90)
        hist_prices, hist_days = get_historical_prices_with_dates(ticker, days_back=days_back)
        
        if len(hist_prices) > 1:
            # Frame index determines how far back in time we start the backtest
            # Frame 0 = farthest back, Frame n_frames-1 = most recent
            backtest_start_idx = max(0, len(hist_prices) - max(frame_index + 1, 1))
            
            # Get the realized path from backtest start to today (end of historical data)
            if backtest_start_idx < len(hist_prices):
                realized = hist_prices[backtest_start_idx:]
                # Normalize so the first realized price equals our simulation starting spot
                if len(realized) > 0 and realized[0] > 0:
                    hist_realized_path = realized * (spot / realized[0])
    except Exception:
        hist_realized_path = None

    # Left panel: reveal Monte Carlo paths progressively.
    n_visible_paths = min(80, current_paths.shape[1])
    for idx in range(n_visible_paths):
        ax_paths.plot(current_paths[:, idx], color=colors["paths"], linewidth=0.9, alpha=0.18)
    ax_paths.plot(np.mean(current_paths, axis=1), color=colors["spot"], linewidth=2.8, label="Mean Monte Carlo path")
    if hist_realized_path is not None and len(hist_realized_path) > 1:
        ax_paths.plot(hist_realized_path, color=colors["mc"], linewidth=3.0, linestyle="--", label="Realized price path", alpha=0.85)
    ax_paths.axhline(spot, color=colors["accent"], linestyle="--", linewidth=1.4, alpha=0.9, label="Starting spot")
    ax_paths.set_title(f"{ticker} {option_type.upper()} | Monte Carlo path evolution", color=colors["text"], fontsize=15, fontweight="bold")
    ax_paths.set_xlabel("Time step", color=colors["text"])
    ax_paths.set_ylabel("Underlying price", color=colors["text"])
    ax_paths.tick_params(colors=colors["text"])
    ax_paths.grid(True, color=colors["grid"], alpha=0.28, linestyle="--", linewidth=0.8)
    for spine in ax_paths.spines.values():
        spine.set_color(colors["grid"])
    leg_paths = ax_paths.legend(loc="upper left", frameon=True, facecolor="#111827", edgecolor=colors["accent"], framealpha=0.95, fontsize=11, title="Monte Carlo Paths")
    for text in leg_paths.get_texts():
        text.set_color(colors["text"])
    leg_paths.get_title().set_color(colors["accent"])

    # Right panel: compare market vs model, and reprice at the current step.
    ax_prices.plot(strikes, market, color=colors["market"], linewidth=3.0, marker="o", markersize=6, label="Real market price")
    ax_prices.plot(strikes, bs_hist, color=colors["bs"], linewidth=2.6, marker="s", markersize=5.5, linestyle="--", label="Black-Scholes (historical vol)")
    ax_prices.plot(strikes, mc_hist, color=colors["mc"], linewidth=2.6, marker="^", markersize=5.5, linestyle=":", label="Monte Carlo (historical vol)")
    ax_prices.fill_between(strikes, mc_low, mc_high, color=colors["mc"], alpha=0.10, label="Monte Carlo 95% CI")

    # Show how the model curves move as spot/time changes.
    ax_prices.plot(strikes, bs_current, color=colors["bs"], linewidth=1.5, alpha=0.45, linestyle="-")
    ax_prices.plot(strikes, mc_current, color=colors["mc"], linewidth=1.5, alpha=0.45, linestyle="-")

    top_row = _pick_top_strike(df)
    best_strike = float(top_row["strike"])
    best_market = float(top_row["market_price"])
    best_bs = float(top_row["bs_price_histvol"])
    best_mc = float(top_row["mc_price_histvol"])
    ax_prices.scatter([best_strike], [best_market], s=170, color=colors["accent"], edgecolor="white", linewidth=1.2, zorder=5)
    ax_prices.annotate(
        f"Top gap strike {best_strike:.0f}\nMkt {best_market:.2f}\nBS Δ{best_bs - best_market:+.2f}\nMC Δ{best_mc - best_market:+.2f}",
        xy=(best_strike, best_market),
        xytext=(0.03, 0.97),
        textcoords="axes fraction",
        va="top",
        ha="left",
        fontsize=10,
        color=colors["text"],
        bbox=dict(facecolor="#111827", edgecolor=colors["accent"], alpha=0.92, boxstyle="round,pad=0.45"),
    )

    ax_prices.set_title(f"{ticker} {option_type.upper()} | Market vs Model", color=colors["text"], fontsize=15, fontweight="bold")
    ax_prices.set_xlabel("Strike", color=colors["text"])
    ax_prices.set_ylabel("Option price", color=colors["text"])
    ax_prices.tick_params(colors=colors["text"])
    ax_prices.grid(True, color=colors["grid"], alpha=0.28, linestyle="--", linewidth=0.8)
    for spine in ax_prices.spines.values():
        spine.set_color(colors["grid"])
    leg = ax_prices.legend(loc="upper right", frameon=True, facecolor="#111827", edgecolor=colors["accent"], framealpha=0.95, fontsize=11, title="Pricing Models", ncol=1)
    for text in leg.get_texts():
        text.set_color(colors["text"])
    leg.get_title().set_color(colors["accent"])

    frame_label = f"Frame {frame_index + 1}/{n_frames} | Remaining maturity {remaining_time:.3f}y | Mean spot {current_mean_spot:.2f} | Expiry {expiry}"
    fig.text(0.5, 0.015, frame_label, ha="center", va="bottom", color=colors["text"], fontsize=10)

    summary = (
        f"Contracts: {len(df)} | BS MAE: {df['abs_error_bs_hist'].mean():.3f} | MC MAE: {df['abs_error_mc_hist'].mean():.3f}"
    )
    fig.text(0.5, 0.04, summary, ha="center", va="bottom", color=colors["accent"], fontsize=10)

    fig.tight_layout(rect=(0, 0.06, 1, 1))
    frame_path = output_dir / f"_showcase_{ticker}_{option_type}_{frame_index:02d}.png"
    fig.savefig(frame_path, dpi=160, facecolor=colors["bg"], bbox_inches="tight")
    plt.close(fig)
    return imageio.imread(frame_path)


def build_showcase_gif(
    studies: Iterable[ShowcaseStudy],
    output_path: Path,
    fps: int = 3,
    frames_per_stock: int = 32,
    n_plot_paths: int = 120,
    mc_paths_per_frame: int = 8000,
    seed: int = 42,
) -> Path:
    studies = list(studies)
    if not studies:
        raise ValueError("No studies provided for showcase GIF generation.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = output_path.parent
    frames: list[np.ndarray] = []

    for study_index, study in enumerate(studies):
        df = pd.read_csv(study.csv_path)
        if df.empty:
            raise ValueError(f"No rows found in {study.csv_path}")
        for frame_index in range(frames_per_stock):
            frames.append(
                _render_stock_frame(
                    df=df,
                    study=study,
                    frame_index=frame_index,
                    n_frames=frames_per_stock,
                    output_dir=temp_dir,
                    seed=seed + study_index * 100,
                    n_plot_paths=n_plot_paths,
                    mc_paths_per_frame=mc_paths_per_frame,
                )
            )

    imageio.mimsave(output_path, frames, duration=1.0 / max(fps, 1))
    return output_path
