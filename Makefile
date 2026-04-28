# ===========================================================================
# Makefile — Hybrid Parallel Monte Carlo Risk Engine
# SIT315 M4.T1D Project
# ===========================================================================
# Usage:
#   make all          — build all versions
#   make sequential   — build sequential baseline
#   make openmp       — build OpenMP version
#   make mpi          — build MPI version
#   make hybrid       — build Hybrid MPI+OpenMP (MAIN CONTRIBUTION)
#   make opencl       — build OpenCL GPU version
#   make run_small    — run all versions on small workload
#   make run_medium   — run all versions on medium workload
#   make run_large    — run stress test (large workload)
#   make results      — show results CSV
#   make clean        — remove all binaries
# ===========================================================================

CXX      = g++
MPICXX   = mpic++
CXXFLAGS = -O2 -std=c++17 -Wall
OMPFLAGS = -fopenmp
CLFLAGS  = -lOpenCL

# Workload sizes (adjust based on your machine)
SMALL_STOCKS  = 10
SMALL_SIMS    = 10000
MED_STOCKS    = 100
MED_SIMS      = 100000
LARGE_STOCKS  = 500
LARGE_SIMS    = 1000000
MPI_PROCS     = 4
OMP_THREADS   = 4

SRC = src
BIN = .

.PHONY: all sequential openmp mpi hybrid opencl \
        run_small run_medium run_large results clean setup

all: setup sequential openmp mpi hybrid opencl
	@echo ""
	@echo "✓ All versions compiled successfully."

setup:
	@mkdir -p results

sequential: setup
	$(CXX) $(CXXFLAGS) -o $(BIN)/sequential $(SRC)/sequential.cpp -lm
	@echo "✓ sequential built"

openmp: setup
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -o $(BIN)/openmp_engine $(SRC)/openmp_engine.cpp -lm
	@echo "✓ openmp_engine built"

mpi: setup
	$(MPICXX) $(CXXFLAGS) -o $(BIN)/mpi_engine $(SRC)/mpi_engine.cpp -lm
	@echo "✓ mpi_engine built"

hybrid: setup
	$(MPICXX) $(CXXFLAGS) $(OMPFLAGS) -o $(BIN)/hybrid_engine $(SRC)/hybrid_engine.cpp -lm
	@echo "✓ hybrid_engine built"

opencl: setup
	$(CXX) $(CXXFLAGS) -o $(BIN)/opencl_engine $(SRC)/opencl_engine.cpp $(CLFLAGS) -lm
	@echo "✓ opencl_engine built"

# ── Small Workload (correctness verification) ─────────────────────────────
run_small: all
	@echo ""
	@echo "============================================================"
	@echo " SMALL WORKLOAD: $(SMALL_STOCKS) stocks, $(SMALL_SIMS) simulations"
	@echo "============================================================"
	@echo "--- Sequential ---"
	./sequential $(SMALL_STOCKS) $(SMALL_SIMS) 1
	@echo ""
	@echo "--- OpenMP ($(OMP_THREADS) threads) ---"
	./openmp_engine $(SMALL_STOCKS) $(SMALL_SIMS) 1 $(OMP_THREADS)
	@echo ""
	@echo "--- MPI ($(MPI_PROCS) processes) ---"
	mpirun -np $(MPI_PROCS) ./mpi_engine $(SMALL_STOCKS) $(SMALL_SIMS) 1
	@echo ""
	@echo "--- Hybrid MPI+OpenMP ---"
	mpirun -np $(MPI_PROCS) ./hybrid_engine $(SMALL_STOCKS) $(SMALL_SIMS) 1 $(OMP_THREADS)

# ── Medium Workload (speedup measurement) ────────────────────────────────
run_medium: all
	@echo ""
	@echo "============================================================"
	@echo " MEDIUM WORKLOAD: $(MED_STOCKS) stocks, $(MED_SIMS) simulations"
	@echo "============================================================"
	@echo "--- Sequential ---"
	./sequential $(MED_STOCKS) $(MED_SIMS) 1
	@echo ""
	@echo "--- OpenMP ($(OMP_THREADS) threads) ---"
	./openmp_engine $(MED_STOCKS) $(MED_SIMS) 1 $(OMP_THREADS)
	@echo ""
	@echo "--- MPI ($(MPI_PROCS) processes) ---"
	mpirun -np $(MPI_PROCS) ./mpi_engine $(MED_STOCKS) $(MED_SIMS) 1
	@echo ""
	@echo "--- Hybrid MPI+OpenMP ---"
	mpirun -np $(MPI_PROCS) ./hybrid_engine $(MED_STOCKS) $(MED_SIMS) 1 $(OMP_THREADS)

# ── Large Workload (STRESS TEST — may DNF!) ───────────────────────────────
run_large:
	@echo ""
	@echo "============================================================"
	@echo " STRESS TEST: $(LARGE_STOCKS) stocks, $(LARGE_SIMS) simulations"
	@echo " WARNING: Sequential version may timeout (DNF expected!)"
	@echo "============================================================"
	@echo "--- Sequential STRESS TEST (expect DNF/long wait) ---"
	time ./sequential $(LARGE_STOCKS) $(LARGE_SIMS) 1 || echo "DNF/Timeout as expected"
	@echo ""
	@echo "--- Hybrid (should handle this) ---"
	time mpirun -np $(MPI_PROCS) ./hybrid_engine $(LARGE_STOCKS) $(LARGE_SIMS) 1 $(OMP_THREADS)

results:
	@echo "=== Sequential Results ==="
	@cat results/sequential_results.csv 2>/dev/null || echo "No results yet"
	@echo ""
	@echo "=== OpenMP Results ==="
	@cat results/openmp_results.csv 2>/dev/null || echo "No results yet"
	@echo ""
	@echo "=== MPI Results ==="
	@cat results/mpi_results.csv 2>/dev/null || echo "No results yet"
	@echo ""
	@echo "=== Hybrid Results ==="
	@cat results/hybrid_results.csv 2>/dev/null || echo "No results yet"

clean:
	rm -f sequential openmp_engine mpi_engine hybrid_engine opencl_engine
	@echo "✓ Cleaned"
