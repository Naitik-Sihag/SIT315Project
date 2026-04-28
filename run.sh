#!/bin/bash
# ===========================================================================
# run.sh — Complete Run Script for Monte Carlo Risk Engine
# naitik00007/monte-carlo-risk-engine
# ===========================================================================

echo "========================================================"
echo " Hybrid Parallel Monte Carlo Risk Engine"
echo " naitik00007/monte-carlo-risk-engine"
echo " SIT315 M4.T1D — Docker Deployment Demo"
echo "========================================================"

mkdir -p results

# ── 1. Build Image ──────────────────────────────────────────────────────
echo ""
echo "[1/5] Building Docker image..."
docker build -t naitik00007/monte-carlo-risk-engine .

# ── 2. Small Workload — Sequential ─────────────────────────────────────
echo ""
echo "[2/5] SMALL WORKLOAD — Sequential (10 stocks, 10000 sims)"
docker run --rm naitik00007/monte-carlo-risk-engine \
    bash -c "./sequential 10 10000 1"

# ── 3. Medium Workload — OpenMP ─────────────────────────────────────────
echo ""
echo "[3/5] MEDIUM WORKLOAD — OpenMP (100 stocks, 100000 sims)"
docker run --rm naitik00007/monte-carlo-risk-engine \
    bash -c "./openmp_engine 100 100000 1 4"

# ── 4. Medium Workload — Hybrid MPI+OpenMP (Master+Slave) ───────────────
echo ""
echo "[4/5] MEDIUM WORKLOAD — Hybrid MPI+OpenMP via docker-compose"
echo "      Master + 3 Slaves running in separate containers"
docker-compose up --build --abort-on-container-exit
docker-compose down

# ── 5. STRESS TEST — Large workload sequential (DNF expected) ───────────
echo ""
echo "[5/5] STRESS TEST — Large Sequential (500 stocks, 1000000 sims)"
echo "      This will take very long — demonstrating WHY parallelism is needed"
timeout 60 docker run --rm naitik00007/monte-carlo-risk-engine \
    bash -c "./sequential 500 1000000 1" \
    || echo "STRESS TEST: DNF/Timeout after 60s — as expected!"

echo ""
echo "========================================================"
echo " All runs complete. Check results/ folder for CSVs."
echo " Push to Docker Hub:"
echo "   docker push naitik00007/monte-carlo-risk-engine"
echo "========================================================"
