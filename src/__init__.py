"""Research toolkit for option pricing comparison."""

from .black_scholes import black_scholes_price, implied_volatility_from_price
from .monte_carlo import monte_carlo_option_price, simulate_gbm_paths
from .research import ResearchConfig, run_research

__all__ = [
    "black_scholes_price",
    "implied_volatility_from_price",
    "monte_carlo_option_price",
    "simulate_gbm_paths",
    "ResearchConfig",
    "run_research",
]
