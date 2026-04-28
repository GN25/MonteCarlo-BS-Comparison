from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np

from .black_scholes import black_scholes_price
from .monte_carlo import monte_carlo_option_price, simulate_gbm_paths


def animate_models_evolution(
    spot: float,
    rate: float,
    volatility: float,
    time_to_maturity: float,
    ticker: str,
    strikes: Iterable[float],
    market_prices: Iterable[float],
    option_type: str,
    output_path: Path,
    n_frames: int = 60,
    mc_paths_per_frame: int = 40000,
    seed: int = 42,
    n_plot_paths: int = 200,
    fps: int = 10,
 ) -> None:
    strikes = np.array(list(strikes), dtype=float)
    market_prices = np.array(list(market_prices), dtype=float)

    # Simulate many GBM paths for left panel (visualizing underlying scenarios)
    sim_paths = simulate_gbm_paths(
        spot=spot,
        rate=rate,
        volatility=volatility,
        time_to_maturity=time_to_maturity,
        n_steps=n_frames - 1,
        n_paths=n_plot_paths,
        seed=seed,
    )

    fig, (ax_paths, ax_prices) = plt.subplots(1, 2, figsize=(14, 6))
    plt.style.use("tableau-colorblind10")

    # Neon-friendly palette
    bs_color = "#00E5FF"  # neon cyan
    mc_color = "#FFD400"  # neon gold
    market_color = "#FF2DAA"  # electric pink
    path_color = "#00FF9F"  # teal neon
    mean_spot_color = "#39FF14"  # electric green

    # Left: paths (many, slightly transparent)
    n_to_plot = min(100, sim_paths.shape[1])
    for p in range(n_to_plot):
        ax_paths.plot(sim_paths[:, p], color=path_color, linewidth=0.6, alpha=0.25)
    current_spot_line, = ax_paths.plot([], [], color=mean_spot_color, linewidth=2.0, label="Mean spot")
    ax_paths.set_title(f"Simulated GBM scenarios — {ticker}")
    ax_paths.set_xlabel("Step")
    ax_paths.set_ylabel("Underlying price")

    # Right: pricing curves
    bs_line, = ax_prices.plot([], [], lw=2.6, color=bs_color, label="Black-Scholes")
    mc_line, = ax_prices.plot([], [], lw=2.6, linestyle="--", color=mc_color, label="Monte Carlo")
    market_scatter = ax_prices.scatter(strikes, market_prices, color=market_color, edgecolor="#FFFFFF", linewidth=0.8, zorder=6, s=82, label="Real market price")
    selected_text = ax_prices.text(0.02, 0.95, "", transform=ax_prices.transAxes, va="top", fontsize=9, bbox=dict(facecolor="#111111", alpha=0.7, edgecolor="#39FF14"))

    ax_prices.set_title("Model Prices vs Market (evolving time-to-maturity)")
    ax_prices.set_xlabel("Strike")
    ax_prices.set_ylabel("Option price")
    ax_prices.legend()

    strike_grid = strikes

    # Prepare top-k annotation slots to show most interesting strikes (largest model vs market gaps)
    top_k = 3
    top_texts = [ax_prices.text(0, 0, "", fontsize=9, color="#FFFFFF", bbox=dict(facecolor="#222222", alpha=0.75, edgecolor="#39FF14")) for _ in range(top_k)]
    error_lines_bs = [ax_prices.plot([], [], color=bs_color, linewidth=2.0, alpha=0.95)[0] for _ in range(top_k)]
    error_lines_mc = [ax_prices.plot([], [], color=mc_color, linewidth=2.0, alpha=0.95)[0] for _ in range(top_k)]

    def init():
        ax_prices.set_xlim(strike_grid.min() * 0.95, strike_grid.max() * 1.05)
        # Determine a reasonable y-lim based on market prices and BS at t=0
        bs0 = [black_scholes_price(spot, k, rate, volatility, time_to_maturity, option_type) for k in strike_grid]
        ymax = max(np.nanmax(bs0) * 1.6, np.nanmax(market_prices) * 1.6, 1.0)
        ax_prices.set_ylim(0.0, ymax)
        ax_prices.legend(loc="upper right", frameon=True, facecolor="#111111", edgecolor="#39FF14", framealpha=0.95)
        return []

    def frame(i):
        # Current simulated spots at step i
        cur_spots = sim_paths[i]
        cur_spot_mean = float(np.mean(cur_spots))

        # Remaining time
        remaining = max(time_to_maturity * (1.0 - i / max(1, n_frames - 1)), 1e-6)

        # Compute BS curve at current mean spot
        bs_curve = [black_scholes_price(cur_spot_mean, k, rate, volatility, remaining, option_type) for k in strike_grid]

        # Compute MC curve by simulating terminal prices from the current mean spot
        mc_prices = []
        for k in strike_grid:
            mc = monte_carlo_option_price(
                spot=cur_spot_mean,
                strike=k,
                rate=rate,
                volatility=volatility,
                time_to_maturity=remaining,
                option_type=option_type,
                n_paths=mc_paths_per_frame if mc_paths_per_frame >= 1000 else 1000,
                seed=seed + i + int(k) % 1000,
                antithetic=True,
            )
            mc_prices.append(mc.price)

        # Update left panel highlight (mean spot over steps so far)
        mean_spots = np.mean(sim_paths[: i + 1, :], axis=1)
        current_spot_line.set_data(range(len(mean_spots)), mean_spots)
        ax_paths.set_xlim(0, sim_paths.shape[0] - 1)

        # Update price curves
        bs_line.set_data(strike_grid, bs_curve)
        mc_line.set_data(strike_grid, mc_prices)

        # Annotate most interesting strikes (largest gaps)
        bs_curve_arr = np.array(bs_curve)
        mc_prices_arr = np.array(mc_prices)
        market_arr = np.array(market_prices)
        gaps = np.maximum(np.abs(bs_curve_arr - market_arr), np.abs(mc_prices_arr - market_arr))
        top_idx = np.argsort(gaps)[-top_k:][::-1]

        ymax = ax_prices.get_ylim()[1]
        for slot, idx in enumerate(top_idx):
            k = strike_grid[idx]
            m = market_arr[idx]
            b = bs_curve_arr[idx]
            c = mc_prices_arr[idx]

            # vertical connectors from market to model
            error_lines_bs[slot].set_data([k, k], [m, b])
            error_lines_mc[slot].set_data([k * 1.0008, k * 1.0008], [m, c])

            txt = f"K={k:.0f}\nMkt {m:.2f}\nBS Δ{(b-m):+.2f}\nMC Δ{(c-m):+.2f}"
            xpos = k
            ypos = ymax * (0.88 - slot * 0.12)
            top_texts[slot].set_position((xpos, ypos))
            top_texts[slot].set_text(txt)

        # Update annotation
        selected_text.set_text(f"t/T = {i+1}/{n_frames}  — mean spot {cur_spot_mean:.2f} — remaining {remaining:.3f}y")

        return [current_spot_line, bs_line, mc_line, market_scatter, selected_text] + error_lines_bs + error_lines_mc + top_texts

    anim = animation.FuncAnimation(fig, frame, frames=n_frames, init_func=init, blit=False)

    # Save as GIF using PillowWriter
    try:
        from matplotlib.animation import PillowWriter

        writer = PillowWriter(fps=fps)
        anim.save(str(output_path), writer=writer)
    finally:
        plt.close(fig)
