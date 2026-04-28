from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.research import ResearchConfig, run_research


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare Black-Scholes and Monte Carlo option prices against real listed option prices."
    )
    parser.add_argument("--ticker", type=str, default="AAPL", help="Underlying ticker (default: AAPL)")
    parser.add_argument("--option-type", type=str, default="call", choices=["call", "put"], help="Option type")
    parser.add_argument("--expiry", type=str, default=None, help="Option expiry in YYYY-MM-DD format")
    parser.add_argument("--lookback-days", type=int, default=252, help="Historical window for volatility estimation")
    parser.add_argument(
        "--min-days-to-expiry",
        type=int,
        default=20,
        help="If expiry is not provided, pick the first expiry at least this many days away",
    )
    parser.add_argument(
        "--strikes-window-pct",
        type=float,
        default=0.25,
        help="Analyze strikes inside spot*(1±window_pct)",
    )
    parser.add_argument("--max-contracts", type=int, default=15, help="Maximum contracts to compare")
    parser.add_argument("--mc-paths", type=int, default=200000, help="Monte Carlo paths per contract")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Where to save generated artifacts")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = ResearchConfig(
        ticker=args.ticker,
        option_type=args.option_type,
        expiry=args.expiry,
        lookback_days=args.lookback_days,
        min_days_to_expiry=args.min_days_to_expiry,
        strikes_window_pct=args.strikes_window_pct,
        max_contracts=args.max_contracts,
        mc_paths=args.mc_paths,
        seed=args.seed,
        output_dir=args.output_dir,
    )

    artifacts = run_research(config)
    print("Research completed. Generated files:")
    for name, path in artifacts.items():
        print(f"- {name}: {path}")


if __name__ == "__main__":
    main()
