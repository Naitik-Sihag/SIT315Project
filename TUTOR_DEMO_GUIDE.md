# TUTOR DEMO GUIDE — Monte Carlo Risk Engine
### SIT315 M4.T1D | Naitik Sihag | AACC845368

---

## 🚀 Run Everything With One Command
```bash
chmod +x demo.sh
./demo.sh
```
This compiles all 6 engines → runs all 5 engine types → prints comparison table → saves CSVs → opens dashboard.

**After any code change:** just re-run `./demo.sh` to see updated results.

---

## 📁 File Map — What Each File Does

| File | What It Does |
|------|-------------|
| `src/sequential.cpp` | Single-threaded baseline — shows WHY parallelism is needed |
| `src/openmp_engine.cpp` | OpenMP shared-memory — `#pragma omp parallel for` across threads |
| `src/mpi_engine.cpp` | MPI distributed — `MPI_Gather` collects results from multiple processes |
| `src/hybrid_engine.cpp` | **MAIN** — MPI distributes work + OpenMP parallelises per rank |
| `src/hybrid_engine_lb.cpp` | Hybrid + dynamic load balancing (inverse-time reweighting) |
| `src/opencl_engine.cpp` | GPU acceleration — OpenCL kernel runs one sim path per work-item |
| `demo.sh` | One-command runner — compiles + runs + compares all engines |
| `Makefile` | Build system — `make all`, `make run_small`, etc. |
| `Dockerfile` | Docker container with MPI+OpenMP for cloud deployment |

---

## 🔧 Quick-Change Recipes for Tutor Questions

### 1. "Change the number of threads"
```bash
# Option A: Edit demo.sh line 44
OMP_THREADS=8    # ← change from 4 to 8

# Option B: Edit the .cpp directly
# In openmp_engine.cpp line 87:
omp_set_num_threads(n_threads);  // ← n_threads comes from argv[4]
```

### 2. "Change the confidence level from 95% to 99%"
```cpp
// In ANY .cpp file, change line ~27-28:
#define CONFIDENCE_LEVEL 0.99   // ← was 0.95
```
Then re-run `./demo.sh`.

### 3. "Change the number of simulations"
```bash
# In demo.sh lines 42-47:
LARGE_SIMS=2000000   # ← was 1000000
```
Or pass directly: `./sequential 500 2000000 1`

### 4. "Disable antithetic variates"
```cpp
// In sequential.cpp, around line 168-173, comment out the antithetic path:
for (int sim = 0; sim < n_sims / 2; sim++) {
    for (int i = 0; i < n_stocks; i++) normals[i] = norm(rng);
    auto [l1, l2] = antithetic_loss_pair(portfolio, normals, n_stocks, dt);
    losses.push_back(l1);
    // losses.push_back(l2);   ← COMMENT THIS OUT to disable
}
// Also change n_sims/2 to n_sims in the loop condition
```

### 5. "Change the load-balancing chunk size"
```cpp
// In hybrid_engine_lb.cpp line 45:
#define MIN_CHUNK 128   // ← was 64 (larger = less overhead, coarser balance)

// In hybrid_engine.cpp line 184:
#pragma omp for schedule(dynamic, 256)    // ← change 128 to 256
```

### 6. "Add a new stock to the portfolio"
```cpp
// In any .cpp, the generate_portfolio() function creates synthetic stocks.
// To add a real stock, modify the weight calculation:
portfolio[i].weight = 1.0 / n_stocks;  // Equal weight across all stocks
// Or set custom weights for specific stocks
```

### 7. "Change from dynamic to static OpenMP scheduling"
```cpp
// In openmp_engine.cpp line 110:
#pragma omp for schedule(static)    // ← was schedule(dynamic, 256)
// Static = equal split upfront (good for uniform work)
// Dynamic = grab chunks as threads finish (good for uneven work)
```

### 8. "Change the number of MPI ranks"
```bash
# In demo.sh line 43:
MPI_PROCS=8    # ← was 4
```

---

## 💬 How to Explain Each Concept (2-3 sentences each)

### MPI (Message Passing Interface)
> MPI distributes work across **separate processes** that each have their own memory. Each MPI rank simulates a portion of the Monte Carlo paths, then `MPI_Gatherv` collects all losses to rank 0 for final VaR/ES computation. This enables scaling across **multiple machines** in a cluster.

### OpenMP
> OpenMP uses **compiler directives** (`#pragma omp parallel for`) to split loop iterations across CPU threads within a single process. Each thread has its own RNG seed to avoid race conditions. The `schedule(dynamic, 256)` clause gives idle threads new chunks automatically.

### OpenCL (GPU)
> OpenCL offloads the GBM simulation to the **GPU**, where each work-item computes one full simulation path. The Box-Muller transform generates normal random numbers on-device, and antithetic variates are computed inline. Results transfer back to CPU for VaR/ES sorting.

### Hybrid MPI+OpenMP
> This is the **main contribution** — a two-layer parallelism where MPI distributes across processes (Layer 1) and OpenMP parallelises within each process (Layer 2). With 4 ranks × 4 threads = 16 total workers, it achieves ~10x speedup over sequential. `MPI_THREAD_FUNNELED` ensures only the master thread calls MPI functions.

### Antithetic Variates
> For every random normal vector **z**, we also simulate with **-z** (the mirror). This reduces variance because extreme positive and negative returns partially cancel out, giving more accurate VaR estimates with the same number of simulations. It's essentially "buy one get one free" for simulation accuracy.

### VaR (Value at Risk)
> VaR at 95% confidence means: "There's a 95% chance the portfolio won't lose more than this amount in one day." We sort all simulated losses and take the value at the 95th percentile. It's the industry-standard risk metric used by banks.

### Expected Shortfall (ES / CVaR)
> ES answers: "If we DO lose more than VaR, how bad will it be on average?" It's the mean of all losses beyond the VaR threshold. Basel III/IV regulations now require ES instead of VaR because it captures **tail risk** — the severity of extreme losses.

### Kupiec POF Backtest
> Kupiec tests if VaR is **calibrated correctly** by counting how many times actual losses exceed VaR (exceptions). If exceptions ≈ expected (5% for 95% VaR), the likelihood ratio test gives LR < 3.841 → **PASS**. Too many or too few exceptions → **FAIL** (model is miscalibrated).

### Fissler-Ziegel ES Backtest
> This is a **joint scoring function** (Fissler & Ziegel, 2016) that evaluates the accuracy of both VaR and ES simultaneously. A lower FZ score means better ES accuracy. Unlike Kupiec (which only tests VaR), FZ validates the ES estimate is reliable for Basel III/IV compliance.

### Load Balancing
> In a heterogeneous environment, some MPI ranks run faster than others. Our load balancer **measures each rank's throughput** after iteration 1, then redistributes work proportionally (faster rank gets more sims). OpenMP also uses `schedule(dynamic)` so no thread sits idle within a rank. The `atomic` work-stealing counter handles remaining sims.

---

## 🏗️ Architecture Overview

```
                    ┌─────────────────────────────┐
                    │       demo.sh               │
                    │   (one-command runner)       │
                    └──────────┬──────────────────┘
                               │ compiles & runs
                    ┌──────────▼──────────────────┐
                    │         Makefile             │
                    │   g++ / mpic++ / OpenCL      │
                    └──────────┬──────────────────┘
                               │
        ┌──────────┬───────────┼───────────┬──────────────┐
        ▼          ▼           ▼           ▼              ▼
   sequential  openmp_engine  mpi_engine  hybrid_engine  opencl_engine
   (baseline)  (#pragma omp)  (MPI dist)  (MPI+OMP)     (GPU kernel)
       │           │           │           │              │
       └───────────┴───────────┴───────────┴──────────────┘
                               │
                    ┌──────────▼──────────────────┐
                    │    Shared Core Functions     │
                    │  • generate_portfolio()      │
                    │  • simulate_gbm()            │
                    │  • portfolio_loss()           │
                    │  • compute_var/es()           │
                    │  • kupiec_test()              │
                    │  • antithetic variates        │
                    └──────────┬──────────────────┘
                               │
                    ┌──────────▼──────────────────┐
                    │    results/*.csv             │
                    │    dashboard/risk_dashboard  │
                    └─────────────────────────────┘
```

---

## ⚡ Common Tutor Scenarios

| Tutor Says | What To Do |
|-----------|-----------|
| "Show me the speedup" | Point to the comparison table from `./demo.sh` output |
| "Change threads to 8" | Edit `demo.sh` line 44: `OMP_THREADS=8`, re-run |
| "What if we remove antithetic variates?" | Comment out `losses.push_back(l2)` in sequential.cpp, re-run |
| "How does load balancing work?" | Show `hybrid_engine_lb.cpp` lines 96-125 (`rebalance_work` function) |
| "Show me the MPI communication" | Show `mpi_engine.cpp` lines 107-122 (`MPI_Gather` + `MPI_Gatherv`) |
| "What's the OpenMP pragma?" | Show `openmp_engine.cpp` line 103-110 (`#pragma omp parallel`) |
| "Change confidence to 99%" | Edit `#define CONFIDENCE_LEVEL 0.99` in any .cpp, re-run |
| "What's the GPU doing?" | Show `opencl_engine.cpp` lines 42-104 (GPU kernel source) |
| "Explain Kupiec test" | LR test on exceptions count — see explanation above |
| "Run with more simulations" | Edit `demo.sh`: `LARGE_SIMS=5000000`, re-run |
