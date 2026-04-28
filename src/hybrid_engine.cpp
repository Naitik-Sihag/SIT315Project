/*
 * ===========================================================================
 * Hybrid Parallel Monte Carlo Risk Engine — SIT315 M4.T1D Project
 * FILE: hybrid_engine.cpp — HYBRID MPI + OpenMP Version (MAIN CONTRIBUTION)
 * ===========================================================================
 * THREE-LAYER HYBRID PARALLELISM:
 *   Layer 1 — MPI: distributes portfolio slices across nodes/processes
 *   Layer 2 — OpenMP: parallelises simulation paths within each MPI rank
 *   Layer 3 — (OpenCL GPU kernel in opencl_engine.cpp for GPU acceleration)
 *
 * SIX INNOVATIONS:
 *   1. MPI distributed layer
 *   2. OpenMP shared-memory layer
 *   3. Antithetic Variates variance reduction
 *   4. VaR computation
 *   5. Expected Shortfall (ES/CVaR) — Basel III/IV compliant
 *   6. Statistical Backtesting (Kupiec POF + Fissler-Ziegel FZ scoring)
 *
 * Compile: mpic++ -O2 -fopenmp -o hybrid_engine hybrid_engine.cpp -lm
 * Run:     mpirun -np 4 ./hybrid_engine <stocks> <sims> <horizon> [threads]
 * Example: mpirun -np 4 ./hybrid_engine 100 100000 1 4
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
#include <omp.h>

#define CONFIDENCE_LEVEL 0.95
#define TRADING_DAYS     252
#define SEED             42

// ─── Data Structures ──────────────────────────────────────────────────────
struct StockParam { double mu, sigma, weight; };

struct RiskResult {
    double var_95, es_95;          // Core risk metrics
    double var_99, es_99;          // Additional confidence levels
    int    kupiec_exceptions;
    double kupiec_lr;
    bool   kupiec_passed;
    double fz_score_avg;           // Fissler-Ziegel ES backtest score
    double sim_time_ms;
    double total_time_ms;
    int    mpi_ranks;
    int    omp_threads;
    int    n_stocks;
    int    n_sims;
};

// ─── Portfolio Generation ──────────────────────────────────────────────────
std::vector<StockParam> generate_portfolio(int n) {
    std::mt19937 gen(SEED);
    std::uniform_real_distribution<double> mu_d(0.05, 0.15), sg_d(0.10, 0.40);
    std::vector<StockParam> p(n);
    for (int i = 0; i < n; i++) p[i] = {mu_d(gen), sg_d(gen), 1.0/n};
    return p;
}

// ─── GBM Core ─────────────────────────────────────────────────────────────
inline double gbm_return(double mu, double sigma, double dt, double z) {
    return std::exp((mu - 0.5*sigma*sigma)*dt + sigma*std::sqrt(dt)*z) - 1.0;
}

inline double portfolio_loss(const std::vector<StockParam>& stocks,
                              const std::vector<double>& z, int n, double dt) {
    double ret = 0.0;
    for (int i = 0; i < n; i++)
        ret += stocks[i].weight * gbm_return(stocks[i].mu, stocks[i].sigma, dt, z[i]);
    return -ret;
}

// ─── VaR + ES Calculation ─────────────────────────────────────────────────
double compute_var(std::vector<double>& losses, double conf) {
    std::sort(losses.begin(), losses.end());
    return losses[(int)(conf * losses.size())];
}

double compute_es(const std::vector<double>& sorted_losses, double var_val) {
    double s = 0; int cnt = 0;
    for (double l : sorted_losses) if (l > var_val) { s += l; cnt++; }
    return cnt > 0 ? s/cnt : var_val;
}

// ─── Kupiec POF Test ──────────────────────────────────────────────────────
struct KupiecResult { int x; double expected, lr; bool passed; };

KupiecResult kupiec_pof(const std::vector<double>& losses, double var_val, double conf) {
    int T = losses.size(), x = 0;
    for (double l : losses) if (l > var_val) x++;
    double p = 1.0-conf, ph = (T > 0) ? (double)x/T : 0.0;
    double lr = (ph > 0 && ph < 1 && p > 0 && p < 1) ?
        -2.0*(x*std::log(p/ph) + (T-x)*std::log((1-p)/(1-ph))) : 0.0;
    return {x, p*T, lr, lr < 3.841};
}

// ─── Fissler-Ziegel Joint Scoring Function (ES Backtesting) ───────────────
// Fissler & Ziegel (2016) — strictly consistent scoring for (VaR, ES) pair
double fz_joint_score(double var_est, double es_est,
                      const std::vector<double>& realized_losses, double conf) {
    if (es_est >= 0) return 1e9;
    double total = 0; int cnt = 0;
    for (double loss : realized_losses) {
        double ind = (loss > var_est) ? 1.0 : 0.0;
        double s = (ind / (-es_est)) * (loss - var_est)
                 - std::log(-es_est) + 1.0;
        total += s; cnt++;
    }
    return cnt > 0 ? total/cnt : 0.0;
}

// ─── Main ─────────────────────────────────────────────────────────────────
int main(int argc, char* argv[]) {
    // MPI_THREAD_FUNNELED: only master thread calls MPI (safe for OpenMP+MPI)
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // ── Parse arguments ──────────────────────────────────────────────────
    int n_stocks = 10, n_sims = 10000, horizon = 1;
    int n_threads = omp_get_max_threads();
    if (argc >= 2) n_stocks  = std::atoi(argv[1]);
    if (argc >= 3) n_sims    = std::atoi(argv[2]);
    if (argc >= 4) horizon   = std::atoi(argv[3]);
    if (argc >= 5) n_threads = std::atoi(argv[4]);

    omp_set_num_threads(n_threads);

    if (rank == 0) {
        std::cout << "========================================================\n";
        std::cout << " Monte Carlo Risk Engine — HYBRID MPI + OpenMP\n";
        std::cout << " Three-Layer Parallelism (SIT315 M4.T1D — Theme++)\n";
        std::cout << "========================================================\n";
        std::cout << " Stocks:       " << n_stocks  << "\n";
        std::cout << " Simulations:  " << n_sims    << "\n";
        std::cout << " Horizon:      " << horizon   << " day(s)\n";
        std::cout << " MPI Ranks:    " << size      << "\n";
        std::cout << " OMP Threads:  " << n_threads << " per rank\n";
        std::cout << " Total Workers:" << size * n_threads << "\n\n";
    }

    double t_start = MPI_Wtime();

    auto portfolio = generate_portfolio(n_stocks);
    double dt = (double)horizon / TRADING_DAYS;

    // ── LAYER 1: MPI distributes simulation count across ranks ───────────
    int base_sims = n_sims / size;
    int extra     = n_sims % size;
    int local_sims = base_sims + (rank < extra ? 1 : 0);
    int local_pairs = local_sims / 2;

    std::vector<double> local_losses;
    local_losses.reserve(local_pairs * 2);

    double t_sim_start = MPI_Wtime();

    // ── LAYER 2: OpenMP parallelises paths within each MPI rank ──────────
    // Use dynamic chunk size to balance load across threads
    std::vector<std::vector<double>> thread_losses(n_threads);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        // Per-thread seeded RNG — critical for correctness in parallel
        std::mt19937 rng(SEED + rank * 100000 + tid * 1000);
        std::normal_distribution<double> norm(0.0, 1.0);
        std::vector<double> z(n_stocks), z_anti(n_stocks);
        std::vector<double>& my_losses = thread_losses[tid];
        my_losses.reserve(local_pairs * 2 / n_threads + 2);

        // ── INNOVATION: Antithetic Variates inside parallel loop ─────────
        #pragma omp for schedule(dynamic, 128) nowait
        for (int sim = 0; sim < local_pairs; sim++) {
            // Generate random normal vector
            for (int i = 0; i < n_stocks; i++) {
                z[i]      =  norm(rng);
                z_anti[i] = -z[i]; // Antithetic mirror
            }
            // Original path
            my_losses.push_back(portfolio_loss(portfolio, z, n_stocks, dt));
            // Antithetic path (variance reduction — Hammersley & Morton 1956)
            my_losses.push_back(portfolio_loss(portfolio, z_anti, n_stocks, dt));
        }
    }

    // Merge thread-local results
    for (auto& tl : thread_losses)
        local_losses.insert(local_losses.end(), tl.begin(), tl.end());

    double t_sim_end = MPI_Wtime();

    // ── LAYER 1 continued: Gather all losses to rank 0 ───────────────────
    int local_count = local_losses.size();
    std::vector<int> all_counts(size), all_displs(size);
    MPI_Gather(&local_count, 1, MPI_INT,
               all_counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<double> all_losses;
    if (rank == 0) {
        all_displs[0] = 0;
        for (int i = 1; i < size; i++)
            all_displs[i] = all_displs[i-1] + all_counts[i-1];
        int total = all_displs[size-1] + all_counts[size-1];
        all_losses.resize(total);
    }

    MPI_Gatherv(local_losses.data(), local_count, MPI_DOUBLE,
                all_losses.data(), all_counts.data(), all_displs.data(),
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double t_end = MPI_Wtime();

    if (rank == 0) {
        double sim_ms   = (t_sim_end - t_sim_start) * 1000.0;
        double total_ms = (t_end     - t_start)     * 1000.0;

        // ── INNOVATION 5: VaR + ES (Basel III/IV) ─────────────────────
        double var_95 = compute_var(all_losses, 0.95);
        double es_95  = compute_es(all_losses, var_95);
        double var_99 = compute_var(all_losses, 0.99);
        double es_99  = compute_es(all_losses, var_99);

        // ── INNOVATION 6a: Kupiec Backtesting ─────────────────────────
        auto kt = kupiec_pof(all_losses, var_95, 0.95);

        // ── INNOVATION 6b: Fissler-Ziegel ES Backtesting ─────────────
        double fz = fz_joint_score(var_95, -es_95, all_losses, 0.95);

        // ── Output ───────────────────────────────────────────────────
        std::cout << std::fixed << std::setprecision(6);
        std::cout << "─── Risk Metrics (VaR + ES) ─────────────────────────────\n";
        std::cout << " VaR  (95%): " << var_95 * 100 << "%\n";
        std::cout << " ES/CVaR (95%): " << es_95  * 100 << "% [Basel III/IV]\n";
        std::cout << " VaR  (99%): " << var_99 * 100 << "%\n";
        std::cout << " ES/CVaR (99%): " << es_99  * 100 << "%\n";
        std::cout << " Antithetic Variates: ENABLED (variance reduction)\n\n";

        std::cout << "─── Kupiec POF Backtest (VaR Validation) ───────────────\n";
        std::cout << " Exceptions:  " << kt.x << " (expected: " << kt.expected << ")\n";
        std::cout << " LR Statistic:" << kt.lr << " | chi2 critical: 3.841\n";
        std::cout << " Result:      " << (kt.passed ? "PASS ✓" : "FAIL ✗") << "\n\n";

        std::cout << "─── Fissler-Ziegel ES Backtest (Basel III/IV) ──────────\n";
        std::cout << " FZ Score:    " << fz << "\n";
        std::cout << " (Lower FZ = better ES accuracy)\n\n";

        std::cout << "─── Performance ─────────────────────────────────────────\n";
        std::cout << " Simulation:  " << sim_ms   << " ms\n";
        std::cout << " Total:       " << total_ms << " ms\n";
        std::cout << " MPI Ranks:   " << size      << "\n";
        std::cout << " OMP Threads: " << n_threads << " per rank\n";
        std::cout << " Total paths: " << all_losses.size() << "\n";
        std::cout << "========================================================\n";

        // Save results
        std::ofstream out("results/hybrid_results.csv", std::ios::app);
        out << n_stocks << "," << n_sims << "," << horizon << ","
            << var_95 << "," << es_95 << ","
            << total_ms << ",HYBRID," << size << "," << n_threads << "\n";
        out.close();
    }

    MPI_Finalize();
    return 0;
}
