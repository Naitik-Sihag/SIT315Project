#!/usr/bin/env python3
"""
fetch_angelone.py — reads credentials from .env, never hardcoded.
"""
import argparse, json, math, os, subprocess, time
from datetime import datetime, timedelta

def load_env(env_path=".env"):
    for path in [env_path, os.path.join(os.path.dirname(__file__), "..", ".env")]:
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, _, v = line.partition("=")
                        os.environ.setdefault(k.strip(), v.strip())
            break

load_env()

try:
    from SmartApi import SmartConnect
    import pyotp
    SMARTAPI_AVAILABLE = True
except ImportError:
    SMARTAPI_AVAILABLE = False

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

TRADING_DAYS = 252

NSE_SYMBOLS = {
    "RELIANCE":   {"token":"2885",  "exchange":"NSE"},
    "HDFCBANK":   {"token":"1333",  "exchange":"NSE"},
    "INFY":       {"token":"1594",  "exchange":"NSE"},
    "TCS":        {"token":"11536", "exchange":"NSE"},
    "ICICIBANK":  {"token":"4963",  "exchange":"NSE"},
    "BHARTIARTL": {"token":"10604", "exchange":"NSE"},
    "WIPRO":      {"token":"3787",  "exchange":"NSE"},
    "AXISBANK":   {"token":"5900",  "exchange":"NSE"},
    "KOTAKBANK":  {"token":"1922",  "exchange":"NSE"},
    "SBIN":       {"token":"3045",  "exchange":"NSE"},
    "LT":         {"token":"11483", "exchange":"NSE"},
    "HCLTECH":    {"token":"7229",  "exchange":"NSE"},
    "BAJFINANCE": {"token":"317",   "exchange":"NSE"},
    "MARUTI":     {"token":"10999", "exchange":"NSE"},
    "SUNPHARMA":  {"token":"3351",  "exchange":"NSE"},
    "TITAN":      {"token":"3506",  "exchange":"NSE"},
    "NESTLEIND":  {"token":"17963", "exchange":"NSE"},
    "POWERGRID":  {"token":"14977", "exchange":"NSE"},
    "ULTRACEMCO": {"token":"11532", "exchange":"NSE"},
    "ASIANPAINT": {"token":"236",   "exchange":"NSE"},
}

def compute_gbm_params(candles):
    closes = [c[4] for c in candles if len(c) >= 5]
    if len(closes) < 5:
        return 0.10, 0.25
    if NUMPY_AVAILABLE:
        c = np.array(closes, dtype=float)
        lr = np.log(c[1:]/c[:-1])
        sigma = float(lr.std()  * math.sqrt(TRADING_DAYS))
        mu    = float(lr.mean() * TRADING_DAYS + 0.5*sigma**2)
    else:
        lr = [math.log(closes[i]/closes[i-1]) for i in range(1,len(closes))]
        mean_r = sum(lr)/len(lr)
        sigma  = math.sqrt(sum((r-mean_r)**2 for r in lr)/max(len(lr)-1,1)*TRADING_DAYS)
        mu     = mean_r*TRADING_DAYS + 0.5*sigma**2
    return mu, sigma

def demo_portfolio(n):
    print("[Demo Mode] Using pre-calibrated NSE parameters")
    data = [
        ("RELIANCE",0.12,0.22,0.18),("HDFCBANK",0.11,0.19,0.15),
        ("INFY",0.14,0.28,0.12),("TCS",0.10,0.20,0.11),
        ("ICICIBANK",0.13,0.24,0.10),("BHARTIARTL",0.15,0.26,0.08),
        ("WIPRO",0.09,0.23,0.07),("AXISBANK",0.12,0.27,0.06),
        ("KOTAKBANK",0.10,0.21,0.05),("SBIN",0.11,0.29,0.04),
        ("LT",0.13,0.24,0.04),("HCLTECH",0.12,0.25,0.02),
        ("BAJFINANCE",0.16,0.32,0.02),("MARUTI",0.11,0.27,0.02),
        ("SUNPHARMA",0.09,0.23,0.01),("TITAN",0.18,0.30,0.01),
        ("NESTLEIND",0.08,0.18,0.01),("POWERGRID",0.07,0.16,0.01),
        ("ULTRACEMCO",0.10,0.24,0.01),("ASIANPAINT",0.09,0.22,0.01),
    ][:n]
    tw = sum(p[3] for p in data) or 1.0
    return [(p[0],p[1],p[2],p[3]/tw,None) for p in data]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--client-id",   default=os.environ.get("ANGELONE_CLIENT_ID"))
    p.add_argument("--api-key",     default=os.environ.get("ANGELONE_API_KEY"))
    p.add_argument("--totp-secret", default=os.environ.get("ANGELONE_TOTP_SECRET"))
    p.add_argument("--password",    default=os.environ.get("ANGELONE_PASSWORD","1234"))
    p.add_argument("--stocks",  type=int, default=10)
    p.add_argument("--sims",    type=int, default=100000)
    p.add_argument("--horizon", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--no-docker", action="store_true")
    p.add_argument("--output-json", default="portfolio_params.json")
    args = p.parse_args()

    n = min(args.stocks, len(NSE_SYMBOLS))
    has_creds = all([args.client_id, args.api_key, args.totp_secret])
    use_live  = has_creds and SMARTAPI_AVAILABLE

    print("="*60)
    print(" Monte Carlo Risk Engine — AngelOne SmartAPI")
    print("="*60)

    portfolio_data = []

    if use_live:
        print(f"[Live] Connecting as {args.client_id}...")
        try:
            totp = pyotp.TOTP(args.totp_secret).now()
            smart = SmartConnect(api_key=args.api_key)
            sess = smart.generateSession(clientCode=args.client_id,
                                         password=args.password, totp=totp)
            if not sess.get("status"):
                raise RuntimeError(sess.get("message","Login failed"))
            print(f"[Live] Login successful!\n")

            for sym in list(NSE_SYMBOLS.keys())[:n]:
                info = NSE_SYMBOLS[sym]
                now  = datetime.now()
                candles = smart.getCandleData({
                    "exchange":info["exchange"],"symboltoken":info["token"],
                    "interval":"ONE_DAY",
                    "fromdate":(now-timedelta(days=365)).strftime("%Y-%m-%d %H:%M"),
                    "todate":now.strftime("%Y-%m-%d %H:%M")
                }).get("data",[])
                ltp_r = smart.ltpData(exchange=info["exchange"],
                                      tradingsymbol=sym, symboltoken=info["token"])
                ltp = ltp_r["data"]["ltp"] if ltp_r.get("status") else None
                mu, sigma = compute_gbm_params(candles)
                portfolio_data.append((sym, mu, sigma, 1.0/n, ltp))
                print(f"  {sym:14s} mu={mu:.4f} sigma={sigma:.4f} LTP=₹{ltp or 'N/A'}")
                time.sleep(0.3)
        except Exception as e:
            print(f"[Error] {e}\n[Fallback] Demo mode.")
            portfolio_data = demo_portfolio(n)
    else:
        if not has_creds:
            print("[Info] No credentials in .env — demo mode.\n")
        elif not SMARTAPI_AVAILABLE:
            print("[Warning] Run: pip3 install smartapi-python pyotp\n")
        portfolio_data = demo_portfolio(n)

    out = {
        "stocks":n,"sims":args.sims,"horizon":args.horizon,"threads":args.threads,
        "timestamp":datetime.now().isoformat(),
        "source":"AngelOne Live" if use_live else "Demo NSE Data",
        "portfolio":[{"symbol":p[0],"mu":round(p[1],6),"sigma":round(p[2],6),
                      "weight":round(p[3],6),"ltp_inr":p[4]} for p in portfolio_data]
    }
    with open(args.output_json,"w") as f:
        json.dump(out,f,indent=2)
    print(f"\n[Saved] {args.output_json}")
    print(f" Source: {out['source']} | Stocks: {n} | Sims: {args.sims:,}")

    if not args.no_docker:
        cmd = ["docker","run","--rm","naitik00007/monte-carlo-risk-engine",
               str(n),str(args.sims),str(args.horizon),str(args.threads)]
        print(f"\n[Docker] {' '.join(cmd)}\n")
        try:
            subprocess.run(cmd)
        except FileNotFoundError:
            print("[Warning] Docker not found — run the command above manually.")
    print("\n[Done]")

if __name__ == "__main__":
    main()
