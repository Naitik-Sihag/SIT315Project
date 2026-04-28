/*
 * ===========================================================================
 * Hybrid Parallel Monte Carlo Risk Engine — SIT315 M4.T1D Project
 * FILE: openmp_engine.cpp — OpenMP Shared Memory Version
 * ===========================================================================
 * Parallelises Monte Carlo simulation using OpenMP across CPU threads.
 * Each thread independently generates simulation paths with thread-local RNG.
 *
 * Compile: g++ -O2 -fopenmp -o openmp_engine openmp_engine.cpp -lm
 * Run:     ./openmp_engine <num_stocks> <num_simulations> <time_horizon_days> [num_threads]
 * Example: ./openmp_engine 100 100000 1 8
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
#include <omp.h>

#define CONFIDENCE_LEVEL 0.95
#define TRADING_DAYS     252
#define SEED             42

struct StockParam {
    double mu, sigma, weight;
};

std::vector<StockParam> generate_portfolio(int n_stocks) {
    std::mt19937 gen(SEED);
    std::uniform_real_distribution<double> mu_dist(0.05, 0.15);
    std::uniform_real_distribution<double> sigma_dist(0.10, 0.40);
    std::vector<StockParam> p(n_stocks);
    for (int i = 0; i < n_stocks; i++) {
        p[i] = {mu_dist(gen), sigma_dist(gen), 1.0 / n_stocks};
    }
    return p;
}

double simulate_gbm(double mu, double sigma, double dt, double z) {
    return std::exp((mu - 0.5 * sigma * sigma) * dt + sigma * std::sqrt(dt) * z);
}

double portfolio_loss(const std::vector<StockParam>& stocks,
                      const std::vector<double>& normals, int n, double dt) {
    double ret = 0.0;
    for (int i = 0; i < n; i++) {
        ret += stocks[i].weight * (simulate_gbm(stocks[i].mu, stocks[i].sigma, dt, normals[i]) - 1.0);
    }
    return -ret;
}

double compute_var(std::vector<double>& losses, double conf) {
    std::sort(losses.begin(), losses.end());
    return losses[(int)(conf * losses.size())];
}

double compute_es(const std::vector<double>& sorted_losses, double var_val) {
    double sum = 0.0; int cnt = 0;
    for (double l : sorted_losses) if (l > var_val) { sum += l; cnt++; }
    return cnt > 0 ? sum / cnt : var_val;
}

struct BacktestResult { int n_ex; double expected, lr; bool passed; };

BacktestResult kupiec_test(const std::vector<double>& losses, double var_val, double conf) {
    int T = losses.size(), x = 0;
    for (double l : losses) if (l > var_val) x++;
    double p = 1.0 - conf, ph = (double)x / T;
    double lr = (ph > 0 && ph < 1) ?
        -2.0 * (x * std::log(p / ph) + (T - x) * std::log((1-p)/(1-ph))) : 0.0;
    return {x, p * T, lr, lr < 3.841};
}

int main(int argc, char* argv[]) {
    int n_stocks = 10, n_sims = 10000, horizon = 1, n_threads = omp_get_max_threads();
    if (argc >= 2) n_stocks  = std::atoi(argv[1]);
    if (argc >= 3) n_sims    = std::atoi(argv[2]);
    if (argc >= 4) horizon   = std::atoi(argv[3]);
    if (argc >= 5) n_threads = std::atoi(argv[4]);

    omp_set_num_threads(n_threads);

    std::cout << "========================================================\n";
    std::cout << " Monte Carlo Risk Engine — OpenMP Version\n";
    std::cout << "========================================================\n";
    std::cout << " Stocks: " << n_stocks << " | Sims: " << n_sims
              << " | Threads: " << n_threads << "\n\n";

    auto t_start = std::chrono::high_resolution_clock::now();
    auto portfolio = generate_portfolio(n_stocks);
    double dt = (double)horizon / TRADING_DAYS;

    int total_paths = n_sims;
    std::vector<double> losses(total_paths);

    // ── OpenMP Parallel Monte Carlo ──────────────────────────────────────
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        std::mt19937 rng(SEED + tid); // Per-thread seeded RNG
        std::normal_distribution<double> norm(0.0, 1.0);
        std::vector<double> normals(n_stocks);

        #pragma omp for schedule(dynamic, 256)
        for (int sim = 0; sim < total_paths / 2; sim++) {
            for (int i = 0; i < n_stocks; i++) normals[i] = norm(rng);

            // Original path
            double l1 = portfolio_loss(portfolio, normals, n_stocks, dt);
            losses[sim * 2] = l1;

            // Antithetic path
            for (int i = 0; i < n_stocks; i++) normals[i] = -normals[i];
            double l2 = portfolio_loss(portfolio, normals, n_stocks, dt);
            losses[sim * 2 + 1] = l2;
        }
    }

    auto t_sim = std::chrono::high_resolution_clock::now();

    double var = compute_var(losses, CONFIDENCE_LEVEL);
    double es  = compute_es(losses, var);
    auto   bt  = kupiec_test(losses, var, CONFIDENCE_LEVEL);

    auto t_end = std::chrono::high_resolution_clock::now();
    double sim_ms   = std::chrono::duration<double,std::milli>(t_sim   - t_start).count();
    double total_ms = std::chrono::duration<double,std::milli>(t_end   - t_start).count();

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "─── Risk Metrics ───────────────────────────────────────\n";
    std::cout << " VaR  (95%): " << var * 100 << "%\n";
    std::cout << " ES/CVaR:    " << es  * 100 << "%\n";
    std::cout << " Antithetic Variates: ENABLED\n\n";
    std::cout << "─── Kupiec Backtest ─────────────────────────────────────\n";
    std::cout << " Exceptions: " << bt.n_ex << " / expected: " << bt.expected << "\n";
    std::cout << " LR: " << bt.lr << " | " << (bt.passed ? "PASS ✓" : "FAIL ✗") << "\n\n";
    std::cout << "─── Performance ─────────────────────────────────────────\n";
    std::cout << " Simulation: " << sim_ms   << " ms\n";
    std::cout << " Total:      " << total_ms << " ms\n";
    std::cout << " Threads:    " << n_threads << "\n";
    std::cout << "========================================================\n";

    std::ofstream out("results/openmp_results.csv", std::ios::app);
    out << n_stocks << "," << n_sims << "," << horizon << ","
        << var << "," << es << "," << total_ms << ",OPENMP," << n_threads << "\n";
    out.close();
    return 0;
}
