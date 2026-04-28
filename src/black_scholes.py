from __future__ import annotations

import math
from typing import Literal

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

OptionType = Literal["call", "put"]


def _validate_option_type(option_type: str) -> OptionType:
    normalized = option_type.lower().strip()
    if normalized not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'.")
    return normalized  # type: ignore[return-value]


def black_scholes_price(
    spot: float,
    strike: float,
    rate: float,
    volatility: float,
    time_to_maturity: float,
    option_type: str = "call",
) -> float:
    option_type = _validate_option_type(option_type)

    if spot <= 0 or strike <= 0:
        raise ValueError("spot and strike must be positive.")

    if time_to_maturity <= 0:
        intrinsic = max(spot - strike, 0.0) if option_type == "call" else max(strike - spot, 0.0)
        return float(intrinsic)

    if volatility <= 0:
        forward = spot * math.exp(rate * time_to_maturity)
        discounted_payoff = math.exp(-rate * time_to_maturity) * (
            max(forward - strike, 0.0) if option_type == "call" else max(strike - forward, 0.0)
        )
        return float(discounted_payoff)

    sqrt_t = math.sqrt(time_to_maturity)
    d1 = (
        math.log(spot / strike) + (rate + 0.5 * volatility * volatility) * time_to_maturity
    ) / (volatility * sqrt_t)
    d2 = d1 - volatility * sqrt_t

    if option_type == "call":
        return float(spot * norm.cdf(d1) - strike * math.exp(-rate * time_to_maturity) * norm.cdf(d2))

    return float(strike * math.exp(-rate * time_to_maturity) * norm.cdf(-d2) - spot * norm.cdf(-d1))


def implied_volatility_from_price(
    market_price: float,
    spot: float,
    strike: float,
    rate: float,
    time_to_maturity: float,
    option_type: str = "call",
) -> float:
    option_type = _validate_option_type(option_type)

    if market_price <= 0 or spot <= 0 or strike <= 0 or time_to_maturity <= 0:
        return float("nan")

    discounted_strike = strike * math.exp(-rate * time_to_maturity)
    if option_type == "call":
        lower_bound = max(spot - discounted_strike, 0.0)
        upper_bound = spot
    else:
        lower_bound = max(discounted_strike - spot, 0.0)
        upper_bound = discounted_strike

    # No-arbitrage band check avoids unstable root-finding.
    epsilon = 1e-8
    if market_price < lower_bound - epsilon or market_price > upper_bound + epsilon:
        return float("nan")

    def objective(sigma: float) -> float:
        return black_scholes_price(
            spot=spot,
            strike=strike,
            rate=rate,
            volatility=sigma,
            time_to_maturity=time_to_maturity,
            option_type=option_type,
        ) - market_price

    try:
        return float(brentq(objective, 1e-6, 5.0, maxiter=300))
    except ValueError:
        return float("nan")


def annualize_daily_volatility(daily_returns: np.ndarray) -> float:
    if len(daily_returns) < 2:
        raise ValueError("Need at least two returns to estimate volatility.")
    return float(np.std(daily_returns, ddof=1) * np.sqrt(252.0))
