# ===========================================================================
# Dockerfile — Hybrid Parallel Monte Carlo Risk Engine
# Docker Hub: naitik00007/monte-carlo-risk-engine
# ===========================================================================
FROM ubuntu:22.04

LABEL maintainer="naitik00007"
LABEL description="Hybrid Parallel Monte Carlo VaR/ES Risk Engine — SIT315 M4.T1D"

# Install dependencies
RUN apt-get update && apt-get install -y \
    g++ \
    make \
    openmpi-bin \
    openmpi-common \
    libopenmpi-dev \
    libgomp1 \
    ocl-icd-opencl-dev \
    opencl-headers \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy source code
COPY src/ ./src/
COPY Makefile ./
RUN mkdir -p results

# Compile all versions (except opencl — no GPU in container)
RUN g++ -O2 -std=c++17 -o sequential src/sequential.cpp -lm
RUN g++ -O2 -std=c++17 -fopenmp -o openmp_engine src/openmp_engine.cpp -lm
RUN mpic++ -O2 -std=c++17 -o mpi_engine src/mpi_engine.cpp -lm
RUN mpic++ -O2 -std=c++17 -fopenmp -o hybrid_engine src/hybrid_engine.cpp -lm

# Default run — hybrid engine, medium workload
# Override with: docker run naitik00007/monte-carlo-risk-engine 500 1000000 1
ENTRYPOINT ["mpirun", "--allow-run-as-root", "-np", "4", "./hybrid_engine"]
CMD ["100", "100000", "1", "4"]
