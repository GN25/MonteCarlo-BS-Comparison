from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class MonteCarloResult:
    price: float
    std_error: float
    ci_low: float
    ci_high: float


def _validate_option_type(option_type: str) -> OptionType:
    normalized = option_type.lower().strip()
    if normalized not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'.")
    return normalized  # type: ignore[return-value]


def monte_carlo_option_price(
    spot: float,
    strike: float,
    rate: float,
    volatility: float,
    time_to_maturity: float,
    option_type: str = "call",
    n_paths: int = 200_000,
    seed: int = 42,
    antithetic: bool = True,
) -> MonteCarloResult:
    option_type = _validate_option_type(option_type)

    if spot <= 0 or strike <= 0:
        raise ValueError("spot and strike must be positive.")

    if n_paths < 2:
        raise ValueError("n_paths must be at least 2.")

    if time_to_maturity <= 0:
        intrinsic = max(spot - strike, 0.0) if option_type == "call" else max(strike - spot, 0.0)
        return MonteCarloResult(price=float(intrinsic), std_error=0.0, ci_low=float(intrinsic), ci_high=float(intrinsic))

    rng = np.random.default_rng(seed)
    if antithetic:
        base_draws = max(1, n_paths // 2)
        z_base = rng.standard_normal(base_draws)
        z = np.concatenate([z_base, -z_base])
    else:
        z = rng.standard_normal(n_paths)

    drift = (rate - 0.5 * volatility * volatility) * time_to_maturity
    diffusion = volatility * math.sqrt(time_to_maturity) * z
    terminal_prices = spot * np.exp(drift + diffusion)

    if option_type == "call":
        payoffs = np.maximum(terminal_prices - strike, 0.0)
    else:
        payoffs = np.maximum(strike - terminal_prices, 0.0)

    discounted_payoffs = math.exp(-rate * time_to_maturity) * payoffs
    price = float(np.mean(discounted_payoffs))
    std_error = float(np.std(discounted_payoffs, ddof=1) / math.sqrt(len(discounted_payoffs)))
    ci_half_width = 1.96 * std_error

    return MonteCarloResult(
        price=price,
        std_error=std_error,
        ci_low=price - ci_half_width,
        ci_high=price + ci_half_width,
    )


def simulate_gbm_paths(
    spot: float,
    rate: float,
    volatility: float,
    time_to_maturity: float,
    n_steps: int = 126,
    n_paths: int = 40,
    seed: int = 42,
) -> np.ndarray:
    if spot <= 0:
        raise ValueError("spot must be positive.")

    if n_steps <= 0 or n_paths <= 0:
        raise ValueError("n_steps and n_paths must be positive integers.")

    if time_to_maturity <= 0:
        return np.full((n_steps + 1, n_paths), float(spot))

    rng = np.random.default_rng(seed)
    dt = time_to_maturity / n_steps
    shocks = rng.standard_normal((n_steps, n_paths))
    increments = (rate - 0.5 * volatility * volatility) * dt + volatility * math.sqrt(dt) * shocks

    log_paths = np.vstack([np.zeros((1, n_paths)), np.cumsum(increments, axis=0)])
    return spot * np.exp(log_paths)
