#!/usr/bin/env python3
"""
===========================================================================
fetch_data.py — Real S&P 500 Data Fetcher
SIT315 M4.T1D — Monte Carlo Risk Engine
===========================================================================
Fetches real historical stock data from Yahoo Finance using yfinance API.
Computes annualised mu (drift) and sigma (volatility) for each stock.
Outputs parameters in a format ready for the C++ Monte Carlo engine.

Install: pip install yfinance pandas numpy
Run:     python3 fetch_data.py --stocks 10
         python3 fetch_data.py --stocks 100
         python3 fetch_data.py --stocks 500
===========================================================================
"""

import yfinance as yf
import pandas as pd
import numpy as np
import argparse
import json
import os
from datetime import datetime, timedelta

# ── Top S&P 500 stocks (representative sample) ───────────────────────────
SP500_TICKERS = [
    # Tech
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "TSLA", "AVGO", "AMD", "ORCL",
    "INTC", "CRM", "ADBE", "QCOM", "TXN", "MU", "AMAT", "LRCX", "KLAC", "SNPS",
    # Finance
    "JPM", "BAC", "WFC", "GS", "MS", "BLK", "C", "AXP", "SPGI", "MCO",
    "USB", "PNC", "TFC", "COF", "SCHW", "CME", "ICE", "CB", "MMC", "AON",
    # Healthcare
    "UNH", "JNJ", "LLY", "PFE", "ABBV", "MRK", "TMO", "ABT", "DHR", "BMY",
    "AMGN", "GILD", "ISRG", "SYK", "MDT", "ZTS", "REGN", "VRTX", "HCA", "ELV",
    # Consumer
    "AMZN", "HD", "MCD", "NKE", "SBUX", "TGT", "LOW", "TJX", "COST", "WMT",
    "PG", "KO", "PEP", "PM", "MO", "EL", "CL", "GIS", "K", "HSY",
    # Energy
    "XOM", "CVX", "COP", "EOG", "SLB", "MPC", "PSX", "VLO", "OXY", "HAL",
    # Industrial
    "CAT", "DE", "HON", "GE", "MMM", "UPS", "FDX", "RTX", "LMT", "BA",
    "NOC", "GD", "EMR", "ETN", "PH", "ROK", "IR", "CARR", "OTIS", "TT",
    # Utilities / Real Estate
    "NEE", "DUK", "SO", "D", "AEP", "EXC", "SRE", "XEL", "ED", "ETR",
    "AMT", "PLD", "CCI", "EQIX", "PSA", "O", "SPG", "VICI", "AVB", "EQR",
    # Materials / Others
    "LIN", "APD", "ECL", "SHW", "FCX", "NEM", "DOW", "DD", "PPG", "ALB",
    # More Tech/Growth
    "NOW", "PANW", "CRWD", "SNOW", "DDOG", "ZS", "NET", "OKTA", "MDB", "TTD",
    "UBER", "LYFT", "ABNB", "DASH", "COIN", "RBLX", "U", "PLTR", "SOFI", "HOOD",
    # ETFs as proxies
    "SPY", "QQQ", "IWM", "DIA", "VTI", "VOO", "VEA", "VWO", "GLD", "SLV",
    # Additional large caps
    "V", "MA", "PYPL", "SQ", "FIS", "FISV", "GPN", "WEX", "AFRM", "UPST",
    "BRK-B", "LEN", "DHI", "PHM", "TOL", "NVR", "MDC", "MTH", "TMHC", "KBH",
    "T", "VZ", "TMUS", "CMCSA", "CHTR", "DIS", "NFLX", "WBD", "PARA", "FOX",
    "CVS", "WBA", "RAD", "MCK", "CAH", "ACI", "KR", "SFM", "GO", "CASY",
    "F", "GM", "STLA", "TM", "HMC", "RIVN", "LCID", "FSR", "NIO", "LI",
]

# Remove duplicates
SP500_TICKERS = list(dict.fromkeys(SP500_TICKERS))


def fetch_stock_params(tickers, period="2y"):
    """
    Fetch historical prices and compute annualised mu and sigma.
    Returns DataFrame with columns: ticker, mu, sigma, weight
    """
    print(f"\n Fetching {len(tickers)} stocks from Yahoo Finance...")
    print(f" Period: {period} (2 years of daily data)\n")

    results = []
    failed  = []

    for i, ticker in enumerate(tickers):
        try:
            stock = yf.Ticker(ticker)
            hist  = stock.history(period=period)

            if hist.empty or len(hist) < 50:
                failed.append(ticker)
                continue

            # Daily log returns
            prices       = hist['Close'].values
            log_returns  = np.diff(np.log(prices))

            # Annualise (252 trading days)
            mu_daily     = np.mean(log_returns)
            sigma_daily  = np.std(log_returns, ddof=1)
            mu_annual    = mu_daily    * 252
            sigma_annual = sigma_daily * np.sqrt(252)

            results.append({
                'ticker': ticker,
                'mu':     round(mu_annual,    6),
                'sigma':  round(sigma_annual, 6),
                'weight': 0.0,  # filled below
                'n_days': len(log_returns)
            })

            if (i + 1) % 10 == 0:
                print(f"   Fetched {i+1}/{len(tickers)} stocks...")

        except Exception as e:
            failed.append(ticker)

    if failed:
        print(f"\n  Skipped {len(failed)} stocks: {failed[:5]}...")

    # Equal weight
    n = len(results)
    for r in results:
        r['weight'] = round(1.0 / n, 8)

    df = pd.DataFrame(results)
    return df


def save_for_cpp(df, n_stocks, output_file="data/portfolio_params.txt"):
    """Save parameters in format readable by C++ engine"""
    os.makedirs("data", exist_ok=True)
    subset = df.head(n_stocks).reset_index(drop=True)

    with open(output_file, 'w') as f:
        f.write(f"# Real S&P 500 Portfolio Parameters\n")
        f.write(f"# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# Stocks: {len(subset)}\n")
        f.write(f"# Format: ticker mu sigma weight\n")
        f.write(f"N {len(subset)}\n")
        for _, row in subset.iterrows():
            f.write(f"{row['ticker']} {row['mu']:.6f} {row['sigma']:.6f} {row['weight']:.8f}\n")

    print(f"\n Saved {len(subset)} stocks to {output_file}")
    return output_file


def save_json(df, n_stocks, output_file="data/portfolio_params.json"):
    """Save as JSON for easy inspection"""
    os.makedirs("data", exist_ok=True)
    subset = df.head(n_stocks).to_dict(orient='records')
    with open(output_file, 'w') as f:
        json.dump({
            "generated": datetime.now().isoformat(),
            "n_stocks":  n_stocks,
            "source":    "Yahoo Finance — S&P 500 constituents",
            "period":    "2 years daily returns",
            "stocks":    subset
        }, f, indent=2)
    print(f" Saved JSON to {output_file}")


def print_summary(df, n_stocks):
    """Print summary statistics"""
    subset = df.head(n_stocks)
    print(f"\n{'='*55}")
    print(f" Portfolio Summary ({n_stocks} stocks)")
    print(f"{'='*55}")
    print(f" Avg Annual Return (mu):     {subset['mu'].mean()*100:.2f}%")
    print(f" Avg Annual Volatility:      {subset['sigma'].mean()*100:.2f}%")
    print(f" Min Volatility:             {subset['sigma'].min()*100:.2f}%")
    print(f" Max Volatility:             {subset['sigma'].max()*100:.2f}%")
    print(f" Equal Weight per stock:     {(1/n_stocks)*100:.4f}%")
    print(f"\n Top 5 stocks by return:")
    top5 = subset.nlargest(5, 'mu')[['ticker','mu','sigma']]
    for _, r in top5.iterrows():
        print(f"   {r['ticker']:8s} mu={r['mu']*100:.1f}%  sigma={r['sigma']*100:.1f}%")
    print(f"{'='*55}\n")


def generate_cpp_header(df, n_stocks):
    """Generate a C++ header file with real data embedded"""
    os.makedirs("data", exist_ok=True)
    subset = df.head(n_stocks).reset_index(drop=True)

    with open("data/real_portfolio.h", 'w') as f:
        f.write("// Auto-generated by fetch_data.py\n")
        f.write("// Real S&P 500 data from Yahoo Finance\n")
        f.write(f"// Generated: {datetime.now().strftime('%Y-%m-%d')}\n\n")
        f.write("#pragma once\n")
        f.write("#include <vector>\n")
        f.write("#include <string>\n\n")
        f.write("struct RealStock { std::string ticker; double mu, sigma, weight; };\n\n")
        f.write(f"const int REAL_N_STOCKS = {len(subset)};\n\n")
        f.write("const std::vector<RealStock> REAL_PORTFOLIO = {\n")
        for _, row in subset.iterrows():
            f.write(f'    {{"{row["ticker"]}", {row["mu"]:.6f}, {row["sigma"]:.6f}, {row["weight"]:.8f}}},\n')
        f.write("};\n")

    print(f" Generated C++ header: data/real_portfolio.h")


# ── Main ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch real S&P 500 data for Monte Carlo Risk Engine")
    parser.add_argument("--stocks",  type=int, default=10,   help="Number of stocks (10/100/500)")
    parser.add_argument("--period",  type=str, default="2y", help="History period (1y/2y/5y)")
    args = parser.parse_args()

    n = min(args.stocks, len(SP500_TICKERS))

    print("="*55)
    print(" S&P 500 Data Fetcher — Monte Carlo Risk Engine")
    print(" SIT315 M4.T1D Project")
    print("="*55)

    # Fetch
    df = fetch_stock_params(SP500_TICKERS[:n + 20], period=args.period)

    if df.empty:
        print("ERROR: No data fetched. Check internet connection.")
        exit(1)

    # Save outputs
    save_for_cpp(df, n)
    save_json(df, n)
    generate_cpp_header(df, n)
    print_summary(df, n)

    print(" Now run the engine with real data:")
    print(f"   ./sequential {n} 100000 1")
    print(f"   mpirun -np 4 ./hybrid_engine {n} 100000 1 4")
    print(f"   docker run --rm naitik00007/monte-carlo-risk-engine {n} 100000 1 4")
