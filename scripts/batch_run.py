from __future__ import annotations

import sys
from pathlib import Path
import datetime as dt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.research import ResearchConfig, run_research
from src.showcase import ShowcaseStudy, build_showcase_gif

# Chosen S&P500 tickers for research
TICKERS = ["AAPL", "MSFT", "AMZN", "NVDA", "TSLA"]
OPTION_TYPES = ["call", "put"]


def main(
    tickers: list[str] = TICKERS,
    option_types: list[str] = OPTION_TYPES,
    mc_paths: int = 100_000,
    max_contracts: int = 12,
    output_dir: str = "outputs",
) -> dict[str, Path]:
    outputs_dir = Path(output_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    collected_reports: list[str] = []
    artifacts_map: dict[str, Path] = {}
    showpiece_inputs: dict[str, list[ShowcaseStudy]] = {"call": [], "put": []}

    for ticker in tickers:
        for opt in option_types:
            print(f"Running research for {ticker} {opt}...")
            cfg = ResearchConfig(
                ticker=ticker,
                option_type=opt,
                lookback_days=252,
                min_days_to_expiry=20,
                strikes_window_pct=0.25,
                max_contracts=max_contracts,
                mc_paths=mc_paths,
                seed=42,
                output_dir=output_dir,
            )
            try:
                artifacts = run_research(cfg)
                research_pack = artifacts.get("research_pack")
                if research_pack and research_pack.exists():
                    collected_reports.append(research_pack.read_text())
                artifacts_map[f"{ticker}_{opt}"] = artifacts.get("research_pack")
                table_path = artifacts.get("table")
                if table_path:
                    showpiece_inputs[opt].append(
                        ShowcaseStudy(
                            ticker=ticker,
                            option_type=opt,
                            csv_path=table_path,
                        )
                    )
                print(f"Completed {ticker} {opt}")
            except Exception as e:
                print(f"Failed {ticker} {opt}: {e}")

    # Build combined research report
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    combined_path = outputs_dir / f"research_combined_{timestamp}.md"

    header = "# Combined Research Report\n\n"

    summary_intro = (
        "## Summary\n"
        "- Tested textbook vs market pricing for liquid S&P500 names.\n"
        "- Compared Black-Scholes and Monte Carlo errors against listed option mid prices.\n\n"
    )

    methodology_intro = (
        "## Methodology\n"
        "- Black-Scholes closed form vs risk-neutral Monte Carlo (antithetic sampling).\n"
        "- Listed option mid prices from Yahoo Finance, historical vol from 252-day log returns.\n\n"
    )

    body = header + summary_intro + methodology_intro + "---\n\n"

    for report in collected_reports:
        body += report + "\n\n---\n\n"

    combined_path.write_text(body)
    print(f"Wrote combined research report to: {combined_path}")

    # Two higher-engagement GIFs: one for calls, one for puts.
    call_gif = outputs_dir / f"showcase_calls_{timestamp}.gif"
    put_gif = outputs_dir / f"showcase_puts_{timestamp}.gif"

    if showpiece_inputs["call"]:
        build_showcase_gif(
            sorted(showpiece_inputs["call"], key=lambda x: x.ticker),
            call_gif,
            fps=3,
            frames_per_stock=32,
            n_plot_paths=140,
            mc_paths_per_frame=10000,
        )
        print(f"Wrote call showcase GIF to: {call_gif}")
    if showpiece_inputs["put"]:
        build_showcase_gif(
            sorted(showpiece_inputs["put"], key=lambda x: x.ticker),
            put_gif,
            fps=3,
            frames_per_stock=32,
            n_plot_paths=140,
            mc_paths_per_frame=10000,
        )
        print(f"Wrote put showcase GIF to: {put_gif}")

    return {"combined": combined_path, "call_showcase": call_gif, "put_showcase": put_gif, "individual_packs": artifacts_map}


if __name__ == "__main__":
    main()
