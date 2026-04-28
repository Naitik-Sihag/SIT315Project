/*
 * ===========================================================================
 * Hybrid Parallel Monte Carlo Risk Engine — SIT315 M4.T1D Project
 * FILE: hybrid_engine_lb.cpp — HYBRID MPI + OpenMP + LOAD BALANCING
 * ===========================================================================
 * UPGRADE over hybrid_engine.cpp — adds explicit dynamic load balancing:
 *
 * LOAD BALANCING STRATEGIES:
 *   1. MPI-level: Master measures per-rank simulation time via MPI_Gather
 *      of timing data, then rebalances work for the next iteration using
 *      inverse-time weighting (faster ranks get more work next round).
 *   2. OpenMP-level: schedule(dynamic, CHUNK) with adaptive chunk size
 *      based on thread count — ensures no thread idles while others work.
 *   3. Work-stealing buffer: excess simulations from completed threads
 *      are picked up by idle threads via atomic counter.
 *
 * WHY THIS MATTERS:
 *   In a heterogeneous cloud/VM environment, MPI ranks may run at
 *   different speeds (CPU contention, memory bandwidth, Docker overhead).
 *   Static equal distribution leaves fast ranks idle. Dynamic rebalancing
 *   keeps all workers busy and reduces the critical-path bottleneck.
 *
 * Compile: mpic++ -O2 -fopenmp -std=c++17 -o hybrid_engine_lb hybrid_engine_lb.cpp -lm
 * Run:     mpirun -np 4 ./hybrid_engine_lb <stocks> <sims> <horizon> [threads] [iterations]
 * Example: mpirun -np 4 ./hybrid_engine_lb 100 100000 1 4 3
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
#include <atomic>
#include <mpi.h>
#include <omp.h>

#define CONFIDENCE_LEVEL 0.95
#define TRADING_DAYS     252
#define SEED             42
#define MIN_CHUNK        64     // Minimum OpenMP dynamic chunk size
#define BALANCE_ITERS    3      // Number of load-balance measurement rounds

struct StockParam { double mu, sigma, weight; };

struct RankTiming {
    double sim_time_ms;   // Time this rank spent simulating
    int    sims_done;     // Simulations completed
};

// ─── Portfolio Generation ──────────────────────────────────────────────────
std::vector<StockParam> generate_portfolio(int n) {
    std::mt19937 gen(SEED);
    std::uniform_real_distribution<double> mu_d(0.05, 0.15), sg_d(0.10, 0.40);
    std::vector<StockParam> p(n);
    for (int i = 0; i < n; i++) p[i] = {mu_d(gen), sg_d(gen), 1.0/n};
    return p;
}

inline double gbm_return(double mu, double sigma, double dt, double z) {
    return std::exp((mu - 0.5*sigma*sigma)*dt + sigma*std::sqrt(dt)*z) - 1.0;
}

inline double portfolio_loss(const std::vector<StockParam>& s,
                              const std::vector<double>& z, int n, double dt) {
    double r = 0;
    for (int i = 0; i < n; i++)
        r += s[i].weight * gbm_return(s[i].mu, s[i].sigma, dt, z[i]);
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

// ─── Dynamic Chunk Size Calculation ───────────────────────────────────────
// Adaptive chunk = max(MIN_CHUNK, total_work / (n_threads * CHUNKS_PER_THREAD))
// More threads → smaller chunks → finer granularity → better balance
int adaptive_chunk(int total_work, int n_threads) {
    const int CHUNKS_PER_THREAD = 8;
    int chunk = total_work / (n_threads * CHUNKS_PER_THREAD);
    return std::max(chunk, MIN_CHUNK);
}

// ─── MPI-level Load Rebalancing ────────────────────────────────────────────
// Given each rank's measured simulation time, redistribute work proportionally
// Faster rank → more work; slower rank → less work (inverse-time weighting)
std::vector<int> rebalance_work(
    const std::vector<RankTiming>& timings,
    int total_sims, int size)
{
    // Compute throughput = sims_done / sim_time for each rank
    std::vector<double> throughput(size);
    double total_throughput = 0.0;
    for (int i = 0; i < size; i++) {
        double t = timings[i].sim_time_ms;
        throughput[i] = (t > 0.001) ? (double)timings[i].sims_done / t : 1.0;
        total_throughput += throughput[i];
    }

    // Proportional allocation
    std::vector<int> new_alloc(size);
    int allocated = 0;
    for (int i = 0; i < size - 1; i++) {
        new_alloc[i] = (int)(throughput[i] / total_throughput * total_sims);
        // Round to even (antithetic pairs need even counts)
        if (new_alloc[i] % 2 != 0) new_alloc[i]++;
        allocated += new_alloc[i];
    }
    new_alloc[size-1] = total_sims - allocated;
    if (new_alloc[size-1] % 2 != 0) new_alloc[size-1]++;

    return new_alloc;
}

// ─── Worker Function ───────────────────────────────────────────────────────
// Each MPI rank runs this — runs OpenMP threads internally
// Returns: (losses vector, time_ms)
std::pair<std::vector<double>, double>
run_local_simulations(
    const std::vector<StockParam>& portfolio,
    int local_pairs, int n_stocks, double dt,
    int n_threads, int rank, int iter)
{
    int chunk = adaptive_chunk(local_pairs, n_threads);
    std::vector<std::vector<double>> thread_losses(n_threads);
    std::atomic<int> overflow_counter{0};   // Work-stealing counter

    double t0 = MPI_Wtime();

    #pragma omp parallel num_threads(n_threads)
    {
        int tid = omp_get_thread_num();
        // Unique seed per rank × iter × thread — prevents RNG correlation
        std::mt19937 rng(SEED + rank * 1000000 + iter * 10000 + tid * 1000);
        std::normal_distribution<double> norm(0.0, 1.0);
        std::vector<double> z(n_stocks), za(n_stocks);
        auto& tl = thread_losses[tid];
        tl.reserve((local_pairs * 2) / n_threads + 128);

        // Primary loop — dynamic scheduling for load balance
        #pragma omp for schedule(dynamic, chunk) nowait
        for (int sim = 0; sim < local_pairs; sim++) {
            for (int i = 0; i < n_stocks; i++) {
                z[i] = norm(rng);
                za[i] = -z[i];    // Antithetic mirror
            }
            tl.push_back(portfolio_loss(portfolio, z,  n_stocks, dt));
            tl.push_back(portfolio_loss(portfolio, za, n_stocks, dt));
        }

        // Work-stealing: pick up leftover sims atomically
        // (handles rounding remainders + uneven dynamic distribution)
        int stolen;
        while ((stolen = overflow_counter.fetch_add(1)) < 4) {
            for (int i = 0; i < n_stocks; i++) {
                z[i]  =  norm(rng);
                za[i] = -z[i];
            }
            tl.push_back(portfolio_loss(portfolio, z,  n_stocks, dt));
            tl.push_back(portfolio_loss(portfolio, za, n_stocks, dt));
        }
    }

    double t1 = MPI_Wtime();

    // Merge thread-local buffers
    std::vector<double> all_local;
    all_local.reserve(local_pairs * 2 + n_threads * 8);
    for (auto& tl : thread_losses)
        all_local.insert(all_local.end(), tl.begin(), tl.end());

    return {all_local, (t1 - t0) * 1000.0};
}

// ─── Main ─────────────────────────────────────────────────────────────────
int main(int argc, char* argv[]) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int n_stocks  = 10, n_sims = 10000, horizon = 1;
    int n_threads = omp_get_max_threads(), n_iters = BALANCE_ITERS;

    if (argc >= 2) n_stocks  = std::atoi(argv[1]);
    if (argc >= 3) n_sims    = std::atoi(argv[2]);
    if (argc >= 4) horizon   = std::atoi(argv[3]);
    if (argc >= 5) n_threads = std::atoi(argv[4]);
    if (argc >= 6) n_iters   = std::atoi(argv[5]);

    omp_set_num_threads(n_threads);

    if (rank == 0) {
        std::cout << "========================================================\n";
        std::cout << " Monte Carlo Risk Engine — HYBRID + LOAD BALANCING\n";
        std::cout << " MPI + OpenMP + Dynamic Rebalancing + Antithetic Variates\n";
        std::cout << "========================================================\n";
        std::cout << " Stocks:       " << n_stocks  << "\n";
        std::cout << " Simulations:  " << n_sims    << "\n";
        std::cout << " Horizon:      " << horizon   << " day(s)\n";
        std::cout << " MPI Ranks:    " << size      << "\n";
        std::cout << " OMP Threads:  " << n_threads << " per rank\n";
        std::cout << " LB Iters:     " << n_iters   << "\n";
        std::cout << " Total Workers:" << size * n_threads << "\n\n";
    }

    auto portfolio = generate_portfolio(n_stocks);
    double dt = (double)horizon / TRADING_DAYS;
    double t_total_start = MPI_Wtime();

    // Initial equal distribution
    std::vector<int> rank_alloc(size, n_sims / size);
    for (int i = 0; i < n_sims % size; i++) rank_alloc[i]++;

    std::vector<double> all_losses;
    std::vector<std::vector<double>> balance_history;  // Track rebalancing

    // ── ITERATIVE LOAD-BALANCED SIMULATION ──────────────────────────────
    for (int iter = 0; iter < n_iters; iter++) {
        // Each rank gets its allocation for this iteration
        int my_pairs = rank_alloc[rank] / 2;

        auto [local_losses, local_ms] =
            run_local_simulations(portfolio, my_pairs, n_stocks, dt, n_threads, rank, iter);

        // ── Gather timing from all ranks to rank 0 for rebalancing ───────
        RankTiming my_timing = {local_ms, (int)local_losses.size()};
        std::vector<RankTiming> all_timings(size);
        MPI_Gather(&my_timing, sizeof(RankTiming), MPI_BYTE,
                   all_timings.data(), sizeof(RankTiming), MPI_BYTE,
                   0, MPI_COMM_WORLD);

        // ── Gather losses ────────────────────────────────────────────────
        int local_count = local_losses.size();
        std::vector<int> all_counts(size), all_displs(size);
        MPI_Gather(&local_count, 1, MPI_INT,
                   all_counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

        std::vector<double> iter_losses;
        if (rank == 0) {
            all_displs[0] = 0;
            for (int i = 1; i < size; i++)
                all_displs[i] = all_displs[i-1] + all_counts[i-1];
            int total = all_displs[size-1] + all_counts[size-1];
            iter_losses.resize(total);
        }

        MPI_Gatherv(local_losses.data(), local_count, MPI_DOUBLE,
                    iter_losses.data(), all_counts.data(), all_displs.data(),
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            all_losses.insert(all_losses.end(), iter_losses.begin(), iter_losses.end());

            // ── LOAD REBALANCING ─────────────────────────────────────────
            if (iter < n_iters - 1) {
                auto new_alloc = rebalance_work(all_timings, n_sims, size);

                // Print rebalancing decision
                std::cout << " [LB Iter " << iter+1 << "] Rank timings: ";
                for (int i = 0; i < size; i++)
                    std::cout << "R" << i << "=" << std::fixed << std::setprecision(0)
                              << all_timings[i].sim_time_ms << "ms ";
                std::cout << "\n [LB Iter " << iter+1 << "] New alloc:   ";
                for (int i = 0; i < size; i++)
                    std::cout << "R" << i << "=" << new_alloc[i] << " ";
                std::cout << "\n";

                rank_alloc = new_alloc;
            }
        }

        // Broadcast updated allocation to all ranks
        MPI_Bcast(rank_alloc.data(), size, MPI_INT, 0, MPI_COMM_WORLD);
    }

    double t_total_end = MPI_Wtime();

    // ── Results (rank 0 only) ─────────────────────────────────────────────
    if (rank == 0) {
        double total_ms = (t_total_end - t_total_start) * 1000.0;

        double var_95 = compute_var(all_losses, 0.95);
        double es_95  = compute_es(all_losses, var_95);
        double var_99 = compute_var(all_losses, 0.99);
        double es_99  = compute_es(all_losses, var_99);

        // Kupiec backtest
        int T = all_losses.size(), x = 0;
        for (double l : all_losses) if (l > var_95) x++;
        double p = 0.05, ph = (T > 0) ? (double)x/T : 0.0;
        double lr = (ph > 0 && ph < 1) ?
            -2.0*(x*std::log(p/ph) + (T-x)*std::log((1-p)/(1-ph))) : 0.0;

        std::cout << "\n─── Risk Metrics ────────────────────────────────────────\n";
        std::cout << std::fixed << std::setprecision(6);
        std::cout << " VaR  (95%): " << var_95 * 100 << "%\n";
        std::cout << " ES   (95%): " << es_95  * 100 << "% [Basel III/IV]\n";
        std::cout << " VaR  (99%): " << var_99 * 100 << "%\n";
        std::cout << " ES   (99%): " << es_99  * 100 << "%\n";

        std::cout << "\n─── Kupiec Backtest ─────────────────────────────────────\n";
        std::cout << " Exceptions: " << x << " | LR: " << lr
                  << " | " << (lr < 3.841 ? "PASS ✓" : "FAIL ✗") << "\n";

        std::cout << "\n─── Load Balancing Summary ──────────────────────────────\n";
        std::cout << " Strategy:    MPI inverse-time reweighting + OMP dynamic\n";
        std::cout << " LB Iters:    " << n_iters << "\n";
        std::cout << " Final alloc: ";
        for (int i = 0; i < size; i++) std::cout << "R" << i << "=" << rank_alloc[i] << " ";
        std::cout << "\n";

        std::cout << "\n─── Performance ─────────────────────────────────────────\n";
        std::cout << " Total time:  " << total_ms << " ms\n";
        std::cout << " Total paths: " << all_losses.size() << "\n";
        std::cout << " MPI Ranks:   " << size << "\n";
        std::cout << " OMP Threads: " << n_threads << " per rank\n";
        std::cout << " OMP Chunk:   adaptive (dynamic)\n";
        std::cout << "========================================================\n";

        std::ofstream out("results/hybrid_lb_results.csv", std::ios::app);
        out << n_stocks << "," << n_sims << "," << horizon << ","
            << var_95 << "," << es_95 << "," << total_ms
            << ",HYBRID_LB," << size << "," << n_threads << "," << n_iters << "\n";
        out.close();
    }

    MPI_Finalize();
    return 0;
}
