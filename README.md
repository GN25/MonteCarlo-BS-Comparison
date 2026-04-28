# Black-Scholes vs Real Market Prices (with Monte Carlo)

This project is built as a research engine for options pricing analysis.

It compares:
- Real listed option prices from Yahoo Finance option chains
- Black-Scholes prices
- Monte Carlo prices (risk-neutral simulation)

Then it auto-generates:
- A pricing table (CSV)
- Comparison charts (PNG)
- A markdown report with summary and highlights

## Why this project is useful

It combines three practical elements for analysis:
- **Clear benchmark**: model prices vs real market prices
- **Visual diagnostics**: charts of fit and error
- **Repeatable pipeline**: consistent output across tickers and expiries

## Methodology Snapshot

1. Pull underlying spot price and historical closes.
2. Estimate annualized historical volatility using log-returns.
3. Pull listed options for a target expiry and filter strikes around spot.
4. Price each strike with:
   - Black-Scholes (historical vol)
   - Monte Carlo (historical vol, antithetic sampling)
5. Compute model errors vs market price.
6. Build a research report automatically.

## Project Structure

- `src/black_scholes.py`: closed-form pricing + implied volatility solver
- `src/monte_carlo.py`: Monte Carlo pricer + GBM path simulation
- `src/data_sources.py`: Yahoo Finance spot, vols, option chain, risk-free rate
- `src/research.py`: end-to-end pipeline and artifact generation
- `scripts/run_research.py`: CLI entrypoint
- `outputs/`: generated tables, charts, and markdown reports

## Selected Tickers for This Research

For consistency, this project ships with a recommended universe of five liquid S&P500 names:

- `AAPL` (Apple)
- `MSFT` (Microsoft)
- `AMZN` (Amazon)
- `NVDA` (Nvidia)
- `TSLA` (Tesla)

These were chosen for options liquidity and recognizability, which helps produce clean, stable charts.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Default run:

```bash
python scripts/run_research.py
```

Example with custom parameters:

```bash
python scripts/run_research.py \
  --ticker TSLA \
  --option-type call \
  --lookback-days 252 \
  --max-contracts 20 \
  --mc-paths 300000
```

### Run the bundled batch (calls + puts for recommended tickers)

This will run the research for the five recommended tickers and both option types, then produce a combined report.

```bash
python scripts/batch_run.py
```

If you prefer to run with a different Monte Carlo budget or contract count, call the script directly from Python and pass arguments in `main()` or modify the constants at the top of `scripts/batch_run.py`.

## Typical Output Files

In `outputs/` you will get files like:
- `pricing_table_<ticker>_<type>_<expiry>_<timestamp>.csv`
- `price_comparison_<...>.png`
- `error_comparison_<...>.png`
- `monte_carlo_paths_<...>.png`
- `research_pack_<...>.md`
- `showcase_calls_<...>.gif`
- `showcase_puts_<...>.gif`

## Notes

- This project is for research and education, not financial advice.
- Market data quality and option liquidity can materially impact conclusions.
# MonteCarlo-BS-Comparison
