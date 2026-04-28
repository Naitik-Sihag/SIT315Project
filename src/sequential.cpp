/*
 * ===========================================================================
 * Hybrid Parallel Monte Carlo Risk Engine — SIT315 M4.T1D Project
 * FILE: sequential.cpp — Sequential Baseline
 * ===========================================================================
 * Computes Value at Risk (VaR) and Expected Shortfall (ES/CVaR) using
 * Monte Carlo simulation with Geometric Brownian Motion (GBM).
 * Includes Antithetic Variates variance reduction and Kupiec backtesting.
 *
 * Compile: g++ -O2 -o sequential sequential.cpp -lm
 * Run:     ./sequential <num_stocks> <num_simulations> <time_horizon_days>
 * Example: ./sequential 10 10000 252
 * ===========================================================================
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <numeric>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <sstream>

// ─── Configuration ────────────────────────────────────────────────────────────
#define CONFIDENCE_LEVEL 0.95   // VaR/ES confidence level
#define TRADING_DAYS     252    // Annual trading days
#define SEED             42     // RNG seed for reproducibility

// ─── Stock Parameters (S&P 500 representative values) ─────────────────────────
struct StockParam {
    double mu;     // Drift (annual mean return)
    double sigma;  // Volatility (annual std dev)
    double weight; // Portfolio weight
};

// Generate synthetic S&P 500-like parameters
std::vector<StockParam> generate_portfolio(int n_stocks) {
    std::mt19937 gen(SEED);
    std::uniform_real_distribution<double> mu_dist(0.05, 0.15);
    std::uniform_real_distribution<double> sigma_dist(0.10, 0.40);
    std::vector<StockParam> portfolio(n_stocks);
    for (int i = 0; i < n_stocks; i++) {
        portfolio[i].mu    = mu_dist(gen);
        portfolio[i].sigma = sigma_dist(gen);
        portfolio[i].weight = 1.0 / n_stocks; // Equal weight
    }
    return portfolio;
}

// ─── GBM Price Path Simulation ─────────────────────────────────────────────
double simulate_gbm(double mu, double sigma, double dt, double z) {
    return std::exp((mu - 0.5 * sigma * sigma) * dt + sigma * std::sqrt(dt) * z);
}

// ─── Portfolio Loss Calculation ────────────────────────────────────────────
double portfolio_loss(const std::vector<StockParam>& stocks,
                      const std::vector<double>& normals,
                      int n_stocks, double dt) {
    double return_val = 0.0;
    for (int i = 0; i < n_stocks; i++) {
        double price_ratio = simulate_gbm(stocks[i].mu, stocks[i].sigma, dt, normals[i]);
        return_val += stocks[i].weight * (price_ratio - 1.0);
    }
    return -return_val; // Loss is negative return
}

// ─── Antithetic Variates: run path and its mirror ─────────────────────────
std::pair<double,double> antithetic_loss_pair(const std::vector<StockParam>& stocks,
                                               const std::vector<double>& normals,
                                               int n_stocks, double dt) {
    double loss_orig = portfolio_loss(stocks, normals, n_stocks, dt);

    std::vector<double> anti_normals(n_stocks);
    for (int i = 0; i < n_stocks; i++) anti_normals[i] = -normals[i];
    double loss_anti = portfolio_loss(stocks, anti_normals, n_stocks, dt);

    return {loss_orig, loss_anti};
}

// ─── VaR Calculation ───────────────────────────────────────────────────────
double compute_var(std::vector<double>& losses, double confidence) {
    std::sort(losses.begin(), losses.end());
    int idx = (int)(confidence * losses.size());
    return losses[idx];
}

// ─── Expected Shortfall (CVaR) Calculation ────────────────────────────────
double compute_es(const std::vector<double>& sorted_losses, double var_threshold) {
    double sum = 0.0;
    int count  = 0;
    for (double loss : sorted_losses) {
        if (loss > var_threshold) { sum += loss; count++; }
    }
    return (count > 0) ? sum / count : var_threshold;
}

// ─── Kupiec POF Backtesting ────────────────────────────────────────────────
struct BacktestResult {
    int    n_exceptions;
    double expected_exceptions;
    double lr_statistic;
    bool   passed;
};

BacktestResult kupiec_test(const std::vector<double>& losses, double var_threshold,
                            double confidence, int n_obs) {
    int T = (int)losses.size();
    int x = 0;
    for (double l : losses) if (l > var_threshold) x++;

    double p  = 1.0 - confidence;
    double p_hat = (T > 0) ? (double)x / T : 0.0;

    double lr = 0.0;
    if (p_hat > 0.0 && p_hat < 1.0) {
        lr = -2.0 * (x * std::log(p / p_hat) + (T - x) * std::log((1 - p) / (1 - p_hat)));
    }

    // Chi-squared critical value at 95% = 3.841
    BacktestResult res;
    res.n_exceptions          = x;
    res.expected_exceptions   = p * T;
    res.lr_statistic          = lr;
    res.passed                = (lr < 3.841);
    return res;
}

// ─── Fissler-Ziegel ES Scoring Function ───────────────────────────────────
double fz_score(double var_est, double es_est, double actual_loss) {
    if (es_est >= 0) return 1e9; // Guard
    double indicator = (actual_loss > var_est) ? 1.0 : 0.0;
    double score = (indicator / (-es_est)) * (actual_loss - var_est)
                 - std::log(-es_est) + 1.0;
    return score;
}

// ─── Main ─────────────────────────────────────────────────────────────────
int main(int argc, char* argv[]) {
    int n_stocks = 10, n_sims = 10000, horizon = 1;
    if (argc >= 2) n_stocks = std::atoi(argv[1]);
    if (argc >= 3) n_sims   = std::atoi(argv[2]);
    if (argc >= 4) horizon  = std::atoi(argv[3]);

    std::cout << "========================================================\n";
    std::cout << " Monte Carlo Risk Engine — SEQUENTIAL Baseline\n";
    std::cout << "========================================================\n";
    std::cout << " Stocks: " << n_stocks
              << " | Simulations: " << n_sims
              << " | Horizon: " << horizon << " day(s)\n\n";

    auto t_start = std::chrono::high_resolution_clock::now();

    // Setup
    auto portfolio = generate_portfolio(n_stocks);
    double dt = (double)horizon / TRADING_DAYS;

    std::mt19937 rng(SEED);
    std::normal_distribution<double> norm(0.0, 1.0);

    std::vector<double> losses;
    losses.reserve(n_sims);

    // Monte Carlo with Antithetic Variates
    std::vector<double> normals(n_stocks);
    for (int sim = 0; sim < n_sims / 2; sim++) {
        for (int i = 0; i < n_stocks; i++) normals[i] = norm(rng);
        auto [l1, l2] = antithetic_loss_pair(portfolio, normals, n_stocks, dt);
        losses.push_back(l1);
        losses.push_back(l2);
    }

    auto t_sim = std::chrono::high_resolution_clock::now();

    // VaR & ES
    double var = compute_var(losses, CONFIDENCE_LEVEL);
    double es  = compute_es(losses, var);

    // Backtesting
    auto bt = kupiec_test(losses, var, CONFIDENCE_LEVEL, n_sims);

    // FZ Score (average over tail)
    double fz_total = 0.0; int fz_count = 0;
    for (double l : losses) {
        if (l > var) { fz_total += fz_score(var, -es, l); fz_count++; }
    }
    double fz_avg = fz_count > 0 ? fz_total / fz_count : 0.0;

    auto t_end = std::chrono::high_resolution_clock::now();
    double sim_ms   = std::chrono::duration<double,std::milli>(t_sim   - t_start).count();
    double total_ms = std::chrono::duration<double,std::milli>(t_end   - t_start).count();

    // Results
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "─── Risk Metrics ───────────────────────────────────────\n";
    std::cout << " VaR  (" << (int)(CONFIDENCE_LEVEL*100) << "%): " << var * 100 << "%\n";
    std::cout << " ES/CVaR (" << (int)(CONFIDENCE_LEVEL*100) << "%): " << es * 100 << "%\n";
    std::cout << " Antithetic Variates: ENABLED\n\n";

    std::cout << "─── Kupiec Backtest (VaR Validation) ───────────────────\n";
    std::cout << " Exceptions: " << bt.n_exceptions
              << " (expected: " << bt.expected_exceptions << ")\n";
    std::cout << " LR Statistic: " << bt.lr_statistic
              << " | Result: " << (bt.passed ? "PASS ✓" : "FAIL ✗") << "\n\n";

    std::cout << "─── Fissler-Ziegel ES Backtest ─────────────────────────\n";
    std::cout << " Avg FZ Score: " << fz_avg << "\n\n";

    std::cout << "─── Performance ─────────────────────────────────────────\n";
    std::cout << " Simulation time: " << sim_ms   << " ms\n";
    std::cout << " Total time:      " << total_ms << " ms\n";
    std::cout << " Mode: SEQUENTIAL\n";
    std::cout << "========================================================\n";

    // Save results for comparison
    std::ofstream out("results/sequential_results.csv", std::ios::app);
    out << n_stocks << "," << n_sims << "," << horizon << ","
        << var << "," << es << "," << total_ms << ",SEQUENTIAL\n";
    out.close();

    return 0;
}
