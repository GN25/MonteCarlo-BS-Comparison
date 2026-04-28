from __future__ import annotations

import datetime as dt
from typing import Literal

import numpy as np
import pandas as pd
import yfinance as yf


def get_spot_price(ticker: str) -> float:
    history = yf.Ticker(ticker).history(period="5d", auto_adjust=False)
    closes = history.get("Close")
    if closes is None or closes.dropna().empty:
        raise ValueError(f"Unable to fetch spot price for {ticker}.")
    return float(closes.dropna().iloc[-1])


def get_historical_volatility(ticker: str, lookback_days: int = 252) -> float:
    period = "5y" if lookback_days > 252 else "2y"
    history = yf.Ticker(ticker).history(period=period, auto_adjust=False)
    closes = history.get("Close")
    if closes is None:
        raise ValueError(f"Unable to fetch historical prices for {ticker}.")

    closes = closes.dropna()
    returns = np.log(closes / closes.shift(1)).dropna()
    if len(returns) < max(30, lookback_days // 3):
        raise ValueError(f"Not enough data to estimate volatility for {ticker}.")

    window = returns.tail(lookback_days)
    return float(window.std(ddof=1) * np.sqrt(252.0))


def get_risk_free_rate(default_rate: float = 0.04) -> tuple[float, str]:
    try:
        # ^IRX is the 13-week T-Bill yield index on Yahoo Finance.
        t_bill = yf.Ticker("^IRX").history(period="5d", auto_adjust=False)
        close = t_bill.get("Close")
        if close is not None and not close.dropna().empty:
            rate = float(close.dropna().iloc[-1]) / 100.0
            if 0.0 < rate < 0.25:
                return rate, "Yahoo Finance ^IRX"
    except Exception:
        pass

    return float(default_rate), "Fallback constant"


def _pick_expiry(expiries: list[str], min_days_to_expiry: int) -> str:
    today = dt.date.today()

    parsed: list[tuple[dt.date, str]] = []
    for expiry in expiries:
        try:
            parsed.append((dt.datetime.strptime(expiry, "%Y-%m-%d").date(), expiry))
        except ValueError:
            continue

    if not parsed:
        raise ValueError("No valid expiries returned by data provider.")

    parsed.sort(key=lambda x: x[0])
    for expiry_date, expiry_str in parsed:
        if (expiry_date - today).days >= min_days_to_expiry:
            return expiry_str

    return parsed[-1][1]


def get_option_chain(
    ticker: str,
    option_type: Literal["call", "put"] = "call",
    expiry: str | None = None,
    min_days_to_expiry: int = 20,
) -> tuple[str, pd.DataFrame]:
    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'.")

    yf_ticker = yf.Ticker(ticker)
    expiries = list(yf_ticker.options or [])
    if not expiries:
        raise ValueError(f"No listed options found for {ticker}.")

    selected_expiry = expiry or _pick_expiry(expiries, min_days_to_expiry=min_days_to_expiry)
    if selected_expiry not in expiries:
        raise ValueError(
            f"Expiry {selected_expiry} is not available for {ticker}. Available expiries: {', '.join(expiries[:8])}..."
        )

    chain = yf_ticker.option_chain(selected_expiry)
    raw = chain.calls if option_type == "call" else chain.puts
    if raw.empty:
        raise ValueError(f"No {option_type} contracts found for {ticker} at expiry {selected_expiry}.")

    df = raw.copy()
    bid = df.get("bid", pd.Series(0.0, index=df.index)).fillna(0.0)
    ask = df.get("ask", pd.Series(0.0, index=df.index)).fillna(0.0)
    last = df.get("lastPrice", pd.Series(0.0, index=df.index)).fillna(0.0)

    mid = np.where((bid > 0) & (ask > 0), (bid + ask) / 2.0, last)
    df["marketPrice"] = pd.Series(mid, index=df.index).where(pd.Series(mid, index=df.index) > 0, last)
    df = df[df["marketPrice"] > 0].copy()

    return selected_expiry, df.reset_index(drop=True)


def get_historical_prices(ticker: str, days_back: int = 252) -> np.ndarray:
    """
    Fetch historical closing prices for the past N trading days.
    Returns a numpy array of prices (oldest to newest).
    """
    period = "2y" if days_back > 252 else "1y"
    history = yf.Ticker(ticker).history(period=period, auto_adjust=False)
    closes = history.get("Close")
    if closes is None or closes.dropna().empty:
        raise ValueError(f"Unable to fetch historical prices for {ticker}.")
    
    closes = closes.dropna()
    if len(closes) < days_back:
        return closes.values
    return closes.tail(days_back).values


def get_historical_prices_with_dates(ticker: str, days_back: int = 252) -> tuple[np.ndarray, np.ndarray]:
    """
    Fetch historical closing prices for the past N trading days.
    Returns tuple of (prices, dates) where dates are in days from oldest (0) to newest.
    """
    period = "2y" if days_back > 252 else "1y"
    history = yf.Ticker(ticker).history(period=period, auto_adjust=False)
    closes = history.get("Close")
    if closes is None or closes.dropna().empty:
        raise ValueError(f"Unable to fetch historical prices for {ticker}.")
    
    closes = closes.dropna()
    if len(closes) < days_back:
        prices = closes.values
    else:
        prices = closes.tail(days_back).values
    
    # Create day indices (0 = oldest, len-1 = newest)
    days = np.arange(len(prices), dtype=float)
    return prices, days
