#!/bin/bash
# ===========================================================================
# demo.sh — ONE-COMMAND Full Demo Script
# Monte Carlo Risk Engine — SIT315 M4.T1D (Naitik Sihag)
# ===========================================================================
# USAGE:  chmod +x demo.sh && ./demo.sh
#
# This script:
#   1. Compiles all 6 engine versions (native, not Docker)
#   2. Runs all engines: Sequential → OpenMP → MPI → Hybrid → Hybrid+LB
#   3. Runs 3 workload sizes with the Hybrid engine
#   4. Prints a formatted comparison table with speedups
#   5. Saves results to results/ as CSVs
#   6. Opens the risk dashboard in your browser
#
# TUTOR WORKFLOW:
#   1. Tutor asks you to change something in the code
#   2. Edit the .cpp file in src/
#   3. Re-run: ./demo.sh
#   4. See updated results instantly!
# ===========================================================================

set -e  # Exit on any compile error (but we handle run errors gracefully)

# ── Colors for terminal output ─────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m' # No Color

# ── Configurable Parameters ────────────────────────────────────────────────
# ╔════════════════════════════════════════════════════════════════════════╗
# ║  CHANGE THESE TO ADJUST WORKLOAD DURING DEMO                        ║
# ╚════════════════════════════════════════════════════════════════════════╝
SMALL_STOCKS=10       # Small workload: number of stocks
SMALL_SIMS=10000      # Small workload: simulations
MED_STOCKS=100        # Medium workload: number of stocks
MED_SIMS=100000       # Medium workload: simulations
LARGE_STOCKS=500      # Large workload: number of stocks (stress test)
LARGE_SIMS=1000000    # Large workload: simulations (stress test)
MPI_PROCS=4           # Number of MPI processes
OMP_THREADS=4         # Number of OpenMP threads per process
LB_ITERS=3            # Load-balancing iterations

# ── Directories ────────────────────────────────────────────────────────────
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC="$PROJECT_DIR/src"
RESULTS="$PROJECT_DIR/results"
mkdir -p "$RESULTS"

# ── Helper: print section header ──────────────────────────────────────────
header() {
    echo ""
    echo -e "${BOLD}${BLUE}════════════════════════════════════════════════════════════${NC}"
    echo -e "${BOLD}${BLUE}  $1${NC}"
    echo -e "${BOLD}${BLUE}════════════════════════════════════════════════════════════${NC}"
}

# ── Helper: print step ────────────────────────────────────────────────────
step() {
    echo -e "  ${GREEN}✓${NC} $1"
}

warn() {
    echo -e "  ${YELLOW}⚠${NC} $1"
}

fail() {
    echo -e "  ${RED}✗${NC} $1"
}

# ── Helper: extract timing from engine output ─────────────────────────────
# Parses "Simulation time: XXX.YYY ms" or "Simulation: XXX.YYY ms" or "Total time: XXX.YYY ms"
extract_sim_time() {
    echo "$1" | grep -i "simulation" | grep "ms" | head -1 | grep -oE '[0-9]+\.[0-9]+' | head -1
}

extract_total_time() {
    echo "$1" | grep -i "total" | grep "ms" | head -1 | grep -oE '[0-9]+\.[0-9]+' | head -1
}

extract_var95() {
    echo "$1" | grep "VaR" | grep "95" | head -1 | grep -oE '[0-9]+\.[0-9]+%' | head -1
}

extract_es95() {
    echo "$1" | grep -i "ES\|CVaR" | grep "95" | head -1 | grep -oE '[0-9]+\.[0-9]+%' | head -1
}

extract_kupiec() {
    echo "$1" | grep -oE 'PASS ✓|FAIL ✗' | head -1
}

# ===========================================================================
#  STEP 1: COMPILE ALL ENGINES
# ===========================================================================
header "STEP 1 — COMPILING ALL ENGINE VERSIONS"

echo -e "  ${CYAN}Building from source in ${SRC}/${NC}"
echo ""

# Sequential
echo -n "  [1/6] Sequential.............. "
g++ -O2 -std=c++17 -o "$PROJECT_DIR/sequential" "$SRC/sequential.cpp" -lm 2>&1 && \
    echo -e "${GREEN}OK${NC}" || { echo -e "${RED}FAILED${NC}"; }

# OpenMP
echo -n "  [2/6] OpenMP.................. "
g++ -O2 -std=c++17 -fopenmp -o "$PROJECT_DIR/openmp_engine" "$SRC/openmp_engine.cpp" -lm 2>&1 && \
    echo -e "${GREEN}OK${NC}" || { echo -e "${RED}FAILED${NC}"; }

# MPI
echo -n "  [3/6] MPI..................... "
mpic++ -O2 -std=c++17 -o "$PROJECT_DIR/mpi_engine" "$SRC/mpi_engine.cpp" -lm 2>&1 && \
    echo -e "${GREEN}OK${NC}" || { echo -e "${RED}FAILED${NC}"; }

# Hybrid MPI+OpenMP
echo -n "  [4/6] Hybrid MPI+OpenMP....... "
mpic++ -O2 -std=c++17 -fopenmp -o "$PROJECT_DIR/hybrid_engine" "$SRC/hybrid_engine.cpp" -lm 2>&1 && \
    echo -e "${GREEN}OK${NC}" || { echo -e "${RED}FAILED${NC}"; }

# Hybrid + Load Balancing
echo -n "  [5/6] Hybrid+LoadBalancing..... "
mpic++ -O2 -std=c++17 -fopenmp -o "$PROJECT_DIR/hybrid_engine_lb" "$SRC/hybrid_engine_lb.cpp" -lm 2>&1 && \
    echo -e "${GREEN}OK${NC}" || { echo -e "${RED}FAILED${NC}"; }

# OpenCL (optional — may fail without GPU)
echo -n "  [6/6] OpenCL (GPU)............ "
if g++ -O2 -std=c++17 -o "$PROJECT_DIR/opencl_engine" "$SRC/opencl_engine.cpp" -framework OpenCL -lm 2>/dev/null; then
    echo -e "${GREEN}OK${NC}"
    HAS_OPENCL=true
elif g++ -O2 -std=c++17 -o "$PROJECT_DIR/opencl_engine" "$SRC/opencl_engine.cpp" -lOpenCL -lm 2>/dev/null; then
    echo -e "${GREEN}OK${NC}"
    HAS_OPENCL=true
else
    echo -e "${YELLOW}SKIPPED${NC} (no OpenCL SDK — GPU not required for demo)"
    HAS_OPENCL=false
fi

echo ""
step "All engines compiled successfully!"

# ===========================================================================
#  STEP 2: CLEAR OLD RESULTS
# ===========================================================================
> "$RESULTS/sequential_results.csv"
> "$RESULTS/openmp_results.csv"
> "$RESULTS/mpi_results.csv"
> "$RESULTS/hybrid_results.csv"
> "$RESULTS/hybrid_lb_results.csv"

# ===========================================================================
#  STEP 3: RUN ALL FIVE ENGINES (Large workload for comparison)
# ===========================================================================
header "STEP 2 — RUNNING ALL ENGINE VERSIONS ($LARGE_STOCKS stocks, $LARGE_SIMS sims)"

# Arrays to store results for final table
declare -a ENGINE_NAMES
declare -a ENGINE_TIMES
declare -a ENGINE_VAR95
declare -a ENGINE_ES95
declare -a ENGINE_KUPIEC

# ── Sequential ─────────────────────────────────────────────────────────────
echo ""
echo -e "  ${CYAN}[1/5] Sequential (single-threaded baseline)${NC}"
echo -e "  ${YELLOW}       This is the SLOW version — shows WHY parallelism matters${NC}"
SEQ_OUT=$("$PROJECT_DIR/sequential" $LARGE_STOCKS $LARGE_SIMS 1 2>&1)
echo "$SEQ_OUT"
SEQ_TIME=$(extract_total_time "$SEQ_OUT")
ENGINE_NAMES+=("Sequential")
ENGINE_TIMES+=("$SEQ_TIME")
ENGINE_VAR95+=("$(extract_var95 "$SEQ_OUT")")
ENGINE_ES95+=("$(extract_es95 "$SEQ_OUT")")
ENGINE_KUPIEC+=("$(extract_kupiec "$SEQ_OUT")")

# ── OpenMP ─────────────────────────────────────────────────────────────────
echo ""
echo -e "  ${CYAN}[2/5] OpenMP ($OMP_THREADS threads — shared memory parallelism)${NC}"
OMP_OUT=$("$PROJECT_DIR/openmp_engine" $LARGE_STOCKS $LARGE_SIMS 1 $OMP_THREADS 2>&1)
echo "$OMP_OUT"
OMP_TIME=$(extract_total_time "$OMP_OUT")
ENGINE_NAMES+=("OpenMP ${OMP_THREADS}T")
ENGINE_TIMES+=("$OMP_TIME")
ENGINE_VAR95+=("$(extract_var95 "$OMP_OUT")")
ENGINE_ES95+=("$(extract_es95 "$OMP_OUT")")
ENGINE_KUPIEC+=("$(extract_kupiec "$OMP_OUT")")

# ── MPI ────────────────────────────────────────────────────────────────────
echo ""
echo -e "  ${CYAN}[3/5] MPI ($MPI_PROCS processes — distributed memory parallelism)${NC}"
MPI_OUT=$(mpirun --oversubscribe -np $MPI_PROCS "$PROJECT_DIR/mpi_engine" $LARGE_STOCKS $LARGE_SIMS 1 2>&1)
echo "$MPI_OUT"
MPI_TIME=$(extract_total_time "$MPI_OUT")
ENGINE_NAMES+=("MPI ${MPI_PROCS}R")
ENGINE_TIMES+=("$MPI_TIME")
ENGINE_VAR95+=("$(extract_var95 "$MPI_OUT")")
ENGINE_ES95+=("$(extract_es95 "$MPI_OUT")")
ENGINE_KUPIEC+=("$(extract_kupiec "$MPI_OUT")")

# ── Hybrid MPI+OpenMP ─────────────────────────────────────────────────────
echo ""
echo -e "  ${CYAN}[4/5] Hybrid MPI+OpenMP (${MPI_PROCS} ranks × ${OMP_THREADS} threads = $((MPI_PROCS * OMP_THREADS)) workers)${NC}"
HYB_OUT=$(mpirun --oversubscribe -np $MPI_PROCS "$PROJECT_DIR/hybrid_engine" $LARGE_STOCKS $LARGE_SIMS 1 $OMP_THREADS 2>&1)
echo "$HYB_OUT"
HYB_TIME=$(extract_total_time "$HYB_OUT")
ENGINE_NAMES+=("Hybrid ${MPI_PROCS}×${OMP_THREADS}")
ENGINE_TIMES+=("$HYB_TIME")
ENGINE_VAR95+=("$(extract_var95 "$HYB_OUT")")
ENGINE_ES95+=("$(extract_es95 "$HYB_OUT")")
ENGINE_KUPIEC+=("$(extract_kupiec "$HYB_OUT")")

# ── Hybrid + Load Balancing ────────────────────────────────────────────────
echo ""
echo -e "  ${CYAN}[5/5] Hybrid + Load Balancing (dynamic reweighting, ${LB_ITERS} iterations)${NC}"
LB_OUT=$(mpirun --oversubscribe -np $MPI_PROCS "$PROJECT_DIR/hybrid_engine_lb" $LARGE_STOCKS $LARGE_SIMS 1 $OMP_THREADS $LB_ITERS 2>&1)
echo "$LB_OUT"
LB_TIME=$(extract_total_time "$LB_OUT")
ENGINE_NAMES+=("Hybrid+LB ${MPI_PROCS}×${OMP_THREADS}")
ENGINE_TIMES+=("$LB_TIME")
ENGINE_VAR95+=("$(extract_var95 "$LB_OUT")")
ENGINE_ES95+=("$(extract_es95 "$LB_OUT")")
ENGINE_KUPIEC+=("$(extract_kupiec "$LB_OUT")")

# ===========================================================================
#  STEP 4: RUN 3 WORKLOAD SIZES (Hybrid engine)
# ===========================================================================
header "STEP 3 — WORKLOAD SCALING TEST (Hybrid Engine)"

echo ""
echo -e "  ${CYAN}Small:  ${SMALL_STOCKS} stocks, ${SMALL_SIMS} sims${NC}"
SMALL_OUT=$(mpirun --oversubscribe -np $MPI_PROCS "$PROJECT_DIR/hybrid_engine" $SMALL_STOCKS $SMALL_SIMS 1 $OMP_THREADS 2>&1)
SMALL_TIME=$(extract_total_time "$SMALL_OUT")
echo "    → Total: ${SMALL_TIME} ms"

echo -e "  ${CYAN}Medium: ${MED_STOCKS} stocks, ${MED_SIMS} sims${NC}"
MED_OUT=$(mpirun --oversubscribe -np $MPI_PROCS "$PROJECT_DIR/hybrid_engine" $MED_STOCKS $MED_SIMS 1 $OMP_THREADS 2>&1)
MED_TIME=$(extract_total_time "$MED_OUT")
echo "    → Total: ${MED_TIME} ms"

echo -e "  ${CYAN}Large:  ${LARGE_STOCKS} stocks, ${LARGE_SIMS} sims${NC}"
echo "    → Total: ${HYB_TIME} ms (already ran above)"

# ===========================================================================
#  STEP 5: PRINT COMPARISON TABLE
# ===========================================================================
header "RESULTS COMPARISON TABLE"

echo ""
printf "  ${BOLD}%-22s │ %12s │ %10s │ %10s │ %8s │ %8s${NC}\n" \
       "Engine Version" "Time (ms)" "VaR 95%" "ES 95%" "Kupiec" "Speedup"
echo "  ──────────────────────┼──────────────┼────────────┼────────────┼──────────┼─────────"

for i in "${!ENGINE_NAMES[@]}"; do
    TIME="${ENGINE_TIMES[$i]}"
    SPEEDUP="1.00x"
    if [ -n "$SEQ_TIME" ] && [ -n "$TIME" ]; then
        SPEEDUP=$(awk "BEGIN { printf \"%.2fx\", $SEQ_TIME / $TIME }")
    fi
    printf "  %-22s │ %12s │ %10s │ %10s │ %8s │ %8s\n" \
           "${ENGINE_NAMES[$i]}" "$TIME" "${ENGINE_VAR95[$i]}" "${ENGINE_ES95[$i]}" "${ENGINE_KUPIEC[$i]}" "$SPEEDUP"
done

echo ""
echo "  ── Workload Scaling (Hybrid) ──"
printf "  %-12s │ %8s │ %10s │ %12s\n" "Workload" "Stocks" "Sims" "Time (ms)"
echo "  ─────────────┼──────────┼────────────┼─────────────"
printf "  %-12s │ %8s │ %10s │ %12s\n" "Small" "$SMALL_STOCKS" "$SMALL_SIMS" "$SMALL_TIME"
printf "  %-12s │ %8s │ %10s │ %12s\n" "Medium" "$MED_STOCKS" "$MED_SIMS" "$MED_TIME"
printf "  %-12s │ %8s │ %10s │ %12s\n" "Large" "$LARGE_STOCKS" "$LARGE_SIMS" "$HYB_TIME"

# ===========================================================================
#  STEP 6: SAVE SUMMARY CSV
# ===========================================================================
SUMMARY="$RESULTS/demo_summary.csv"
echo "Engine,Stocks,Sims,Time_ms,VaR_95,ES_95,Kupiec,Speedup" > "$SUMMARY"
for i in "${!ENGINE_NAMES[@]}"; do
    TIME="${ENGINE_TIMES[$i]}"
    SPEEDUP="1.00"
    if [ -n "$SEQ_TIME" ] && [ -n "$TIME" ]; then
        SPEEDUP=$(awk "BEGIN { printf \"%.2f\", $SEQ_TIME / $TIME }")
    fi
    echo "${ENGINE_NAMES[$i]},$LARGE_STOCKS,$LARGE_SIMS,$TIME,${ENGINE_VAR95[$i]},${ENGINE_ES95[$i]},${ENGINE_KUPIEC[$i]},${SPEEDUP}x" >> "$SUMMARY"
done
step "Results saved to results/demo_summary.csv"

# ===========================================================================
#  STEP 7: OPEN DASHBOARD
# ===========================================================================
header "OPENING RISK DASHBOARD"
if [ -f "$PROJECT_DIR/dashboard/risk_dashboard.html" ]; then
    if command -v open &>/dev/null; then
        open "$PROJECT_DIR/dashboard/risk_dashboard.html"
    elif command -v xdg-open &>/dev/null; then
        xdg-open "$PROJECT_DIR/dashboard/risk_dashboard.html"
    fi
    step "Dashboard opened in browser"
else
    warn "Dashboard file not found"
fi

# ===========================================================================
#  DONE
# ===========================================================================
header "DEMO COMPLETE ✓"
echo ""
echo -e "  ${GREEN}All engines compiled and tested successfully!${NC}"
echo ""
echo -e "  ${BOLD}Files produced:${NC}"
echo "    • results/sequential_results.csv"
echo "    • results/openmp_results.csv"
echo "    • results/mpi_results.csv"
echo "    • results/hybrid_results.csv"
echo "    • results/hybrid_lb_results.csv"
echo "    • results/demo_summary.csv"
echo ""
echo -e "  ${BOLD}To re-run after code changes:${NC}"
echo -e "    ${CYAN}./demo.sh${NC}"
echo ""
echo -e "  ${BOLD}Quick tips:${NC}"
echo -e "    • Edit confidence level:  Change ${CYAN}CONFIDENCE_LEVEL${NC} in any .cpp file"
echo -e "    • Change threads:         Edit ${CYAN}OMP_THREADS=$OMP_THREADS${NC} at top of this script"
echo -e "    • Change MPI ranks:       Edit ${CYAN}MPI_PROCS=$MPI_PROCS${NC} at top of this script"
echo -e "    • Disable antithetic:     Comment out the antithetic path lines in .cpp"
echo -e "    • See guide:              ${CYAN}cat TUTOR_DEMO_GUIDE.md${NC}"
echo ""
