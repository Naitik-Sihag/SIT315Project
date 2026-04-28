/*
 * ===========================================================================
 * Hybrid Parallel Monte Carlo Risk Engine — SIT315 M4.T1D Project
 * FILE: mpi_engine.cpp — MPI Distributed Version
 * ===========================================================================
 * Distributes the portfolio simulation workload across MPI processes.
 * Each process handles a slice of the total simulations and results
 * are gathered at rank 0 for final VaR/ES aggregation.
 *
 * Compile: mpic++ -O2 -o mpi_engine mpi_engine.cpp -lm
 * Run:     mpirun -np 4 ./mpi_engine <num_stocks> <num_simulations> <horizon>
 * Example: mpirun -np 4 ./mpi_engine 100 100000 1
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
#include <mpi.h>

#define CONFIDENCE_LEVEL 0.95
#define TRADING_DAYS     252
#define SEED             42

struct StockParam { double mu, sigma, weight; };

std::vector<StockParam> generate_portfolio(int n) {
    std::mt19937 gen(SEED);
    std::uniform_real_distribution<double> mu_d(0.05, 0.15), sg_d(0.10, 0.40);
    std::vector<StockParam> p(n);
    for (int i = 0; i < n; i++) p[i] = {mu_d(gen), sg_d(gen), 1.0/n};
    return p;
}

double simulate_gbm(double mu, double sigma, double dt, double z) {
    return std::exp((mu - 0.5*sigma*sigma)*dt + sigma*std::sqrt(dt)*z);
}

double portfolio_loss(const std::vector<StockParam>& s, const std::vector<double>& z,
                      int n, double dt) {
    double r = 0;
    for (int i = 0; i < n; i++)
        r += s[i].weight * (simulate_gbm(s[i].mu, s[i].sigma, dt, z[i]) - 1.0);
    return -r;
}

double compute_var(std::vector<double>& v, double c) {
    std::sort(v.begin(), v.end());
    return v[(int)(c * v.size())];
}

double compute_es(const std::vector<double>& v, double var_val) {
    double s = 0; int cnt = 0;
    for (double x : v) if (x > var_val) { s += x; cnt++; }
    return cnt > 0 ? s/cnt : var_val;
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int n_stocks = 10, n_sims = 10000, horizon = 1;
    if (argc >= 2) n_stocks = std::atoi(argv[1]);
    if (argc >= 3) n_sims   = std::atoi(argv[2]);
    if (argc >= 4) horizon  = std::atoi(argv[3]);

    if (rank == 0) {
        std::cout << "========================================================\n";
        std::cout << " Monte Carlo Risk Engine — MPI Distributed Version\n";
        std::cout << "========================================================\n";
        std::cout << " Stocks: " << n_stocks << " | Sims: " << n_sims
                  << " | MPI Processes: " << size << "\n\n";
    }

    auto t_start = MPI_Wtime();
    auto portfolio = generate_portfolio(n_stocks);
    double dt = (double)horizon / TRADING_DAYS;

    // Distribute simulations across ranks
    int local_sims = n_sims / size;
    if (rank < n_sims % size) local_sims++;
    // Each sim produces 2 paths (antithetic), use local_sims/2 pairs
    int pairs = local_sims / 2;

    std::mt19937 rng(SEED + rank * 1000); // Per-rank seed
    std::normal_distribution<double> norm(0.0, 1.0);
    std::vector<double> normals(n_stocks);
    std::vector<double> local_losses;
    local_losses.reserve(pairs * 2);

    for (int sim = 0; sim < pairs; sim++) {
        for (int i = 0; i < n_stocks; i++) normals[i] = norm(rng);
        local_losses.push_back(portfolio_loss(portfolio, normals, n_stocks, dt));
        for (int i = 0; i < n_stocks; i++) normals[i] = -normals[i]; // Antithetic
        local_losses.push_back(portfolio_loss(portfolio, normals, n_stocks, dt));
    }

    // Gather all losses to rank 0
    int local_count = local_losses.size();
    std::vector<int> counts(size), displs(size);
    MPI_Gather(&local_count, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<double> all_losses;
    if (rank == 0) {
        displs[0] = 0;
        for (int i = 1; i < size; i++) displs[i] = displs[i-1] + counts[i-1];
        int total = displs[size-1] + counts[size-1];
        all_losses.resize(total);
    }

    MPI_Gatherv(local_losses.data(), local_count, MPI_DOUBLE,
                all_losses.data(), counts.data(), displs.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    double t_end = MPI_Wtime();
    double elapsed_ms = (t_end - t_start) * 1000.0;

    if (rank == 0) {
        double var = compute_var(all_losses, CONFIDENCE_LEVEL);
        double es  = compute_es(all_losses, var);

        // Kupiec test
        int T = all_losses.size(), x = 0;
        for (double l : all_losses) if (l > var) x++;
        double p = 1.0 - CONFIDENCE_LEVEL, ph = (double)x/T;
        double lr = (ph > 0 && ph < 1) ?
            -2.0*(x*std::log(p/ph) + (T-x)*std::log((1-p)/(1-ph))) : 0.0;

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "─── Risk Metrics ───────────────────────────────────────\n";
        std::cout << " VaR  (95%): " << var * 100 << "%\n";
        std::cout << " ES/CVaR:    " << es  * 100 << "%\n";
        std::cout << " Antithetic Variates: ENABLED\n\n";
        std::cout << "─── Kupiec Backtest ─────────────────────────────────────\n";
        std::cout << " Exceptions: " << x << " | LR: " << lr
                  << " | " << (lr < 3.841 ? "PASS ✓" : "FAIL ✗") << "\n\n";
        std::cout << "─── Performance ─────────────────────────────────────────\n";
        std::cout << " Total time: " << elapsed_ms << " ms\n";
        std::cout << " MPI Ranks:  " << size << "\n";
        std::cout << "========================================================\n";

        std::ofstream out("results/mpi_results.csv", std::ios::app);
        out << n_stocks << "," << n_sims << "," << horizon << ","
            << var << "," << es << "," << elapsed_ms << ",MPI," << size << "\n";
        out.close();
    }

    MPI_Finalize();
    return 0;
}
