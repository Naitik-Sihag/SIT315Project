/*
 * ===========================================================================
 * Hybrid Parallel Monte Carlo Risk Engine — SIT315 M4.T1D Project
 * FILE: opencl_engine.cpp — OpenCL GPU Accelerated Version
 * ===========================================================================
 * Uses OpenCL to offload the GBM price path simulation to GPU.
 * The GPU kernel computes one simulation path per work-item.
 * Results are transferred back to CPU for VaR/ES aggregation.
 *
 * Compile: g++ -O2 -o opencl_engine opencl_engine.cpp -lOpenCL -lm
 * Run:     ./opencl_engine <num_stocks> <num_simulations> <horizon>
 * Example: ./opencl_engine 100 100000 1
 *
 * NOTE: Requires OpenCL runtime. Falls back to CPU OpenCL if no GPU found.
 * ===========================================================================
 */

#ifdef __APPLE__
  #include <OpenCL/opencl.h>
#else
  #include <CL/cl.h>
#endif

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
#include <string>

#define CONFIDENCE_LEVEL 0.95
#define TRADING_DAYS     252
#define SEED             42

// ─── OpenCL GBM Kernel Source ─────────────────────────────────────────────
// Each work-item computes ONE simulation path for ALL stocks
const char* GBM_KERNEL = R"CL(
// Simple XorShift64 RNG (fast, suitable for GPU Monte Carlo)
ulong xorshift64(ulong* state) {
    ulong x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

// Box-Muller transform: uniform -> standard normal
float2 box_muller(float u1, float u2) {
    float r = sqrt(-2.0f * log(u1 + 1e-10f));
    float theta = 2.0f * 3.14159265f * u2;
    return (float2)(r * cos(theta), r * sin(theta));
}

// GBM single-step return
float gbm_return(float mu, float sigma, float dt, float z) {
    return exp((mu - 0.5f * sigma * sigma) * dt + sigma * sqrt(dt) * z) - 1.0f;
}

// KERNEL: Each work-item computes one simulation path
__kernel void monte_carlo_gbm(
    __global const float* mu,        // Stock drift parameters
    __global const float* sigma,     // Stock volatility parameters
    __global const float* weight,    // Portfolio weights
    __global float* losses,          // Output: portfolio losses [2 * n_sims]
    const int n_stocks,
    const float dt,
    const int n_sims,
    const ulong seed_offset
) {
    int gid = get_global_id(0);
    if (gid >= n_sims) return;

    // Per-work-item RNG state
    ulong state = seed_offset + (ulong)gid * 6364136223846793005UL + 1;

    float portfolio_return      = 0.0f;
    float portfolio_return_anti = 0.0f;

    // Simulate each stock
    for (int s = 0; s < n_stocks; s++) {
        // Generate uniform random pair
        float u1 = (float)(xorshift64(&state) >> 11) / (float)(1UL << 53);
        float u2 = (float)(xorshift64(&state) >> 11) / (float)(1UL << 53);

        // Box-Muller: get normal pair (z, -z) — antithetic variates built-in
        float2 zz = box_muller(u1, u2);
        float z      =  zz.x;
        float z_anti = -zz.x; // Antithetic mirror

        portfolio_return      += weight[s] * gbm_return(mu[s], sigma[s], dt, z);
        portfolio_return_anti += weight[s] * gbm_return(mu[s], sigma[s], dt, z_anti);
    }

    // Store LOSS = negative return (two paths per work-item)
    losses[gid * 2]     = -portfolio_return;
    losses[gid * 2 + 1] = -portfolio_return_anti; // Antithetic path
}
)CL";

// ─── CPU-side VaR/ES/Backtest ─────────────────────────────────────────────
double compute_var(std::vector<float>& v, double c) {
    std::sort(v.begin(), v.end());
    return v[(int)(c * v.size())];
}

double compute_es(const std::vector<float>& v, double var_val) {
    double s = 0; int cnt = 0;
    for (float x : v) if (x > var_val) { s += x; cnt++; }
    return cnt > 0 ? s/cnt : var_val;
}

// ─── OpenCL Error Helper ──────────────────────────────────────────────────
#define CL_CHECK(err, msg) if(err != CL_SUCCESS){ \
    std::cerr << "OpenCL Error [" << err << "]: " << msg << "\n"; exit(1); }

// ─── Main ─────────────────────────────────────────────────────────────────
int main(int argc, char* argv[]) {
    int n_stocks = 10, n_sims = 10000, horizon = 1;
    if (argc >= 2) n_stocks = std::atoi(argv[1]);
    if (argc >= 3) n_sims   = std::atoi(argv[2]);
    if (argc >= 4) horizon  = std::atoi(argv[3]);

    std::cout << "========================================================\n";
    std::cout << " Monte Carlo Risk Engine — OpenCL GPU Version\n";
    std::cout << "========================================================\n";
    std::cout << " Stocks: " << n_stocks << " | Sims: " << n_sims << "\n\n";

    auto t_start = std::chrono::high_resolution_clock::now();

    // ── Generate portfolio parameters ─────────────────────────────────────
    std::mt19937 gen(SEED);
    std::uniform_real_distribution<float> mu_d(0.05f, 0.15f), sg_d(0.10f, 0.40f);
    std::vector<float> h_mu(n_stocks), h_sigma(n_stocks), h_weight(n_stocks);
    for (int i = 0; i < n_stocks; i++) {
        h_mu[i]     = mu_d(gen);
        h_sigma[i]  = sg_d(gen);
        h_weight[i] = 1.0f / n_stocks;
    }

    float dt = (float)horizon / TRADING_DAYS;
    int n_paths = n_sims; // Each work-item generates 2 paths (antithetic)

    // ── OpenCL Setup ──────────────────────────────────────────────────────
    cl_int err;
    cl_uint num_platforms;
    cl_platform_id platform;
    err = clGetPlatformIDs(1, &platform, &num_platforms);
    CL_CHECK(err, "clGetPlatformIDs");

    cl_device_id device;
    // Try GPU first, fall back to CPU
    err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr);
    if (err != CL_SUCCESS) {
        std::cout << " No GPU found — using CPU OpenCL device\n";
        err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_CPU, 1, &device, nullptr);
        CL_CHECK(err, "clGetDeviceIDs CPU");
    }

    // Print device info
    char dev_name[256];
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(dev_name), dev_name, nullptr);
    std::cout << " OpenCL Device: " << dev_name << "\n\n";

    cl_context ctx = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
    CL_CHECK(err, "clCreateContext");

    cl_command_queue queue = clCreateCommandQueue(ctx, device,
                                CL_QUEUE_PROFILING_ENABLE, &err);
    CL_CHECK(err, "clCreateCommandQueue");

    // ── Build Kernel ──────────────────────────────────────────────────────
    size_t src_len = strlen(GBM_KERNEL);
    cl_program program = clCreateProgramWithSource(ctx, 1, &GBM_KERNEL, &src_len, &err);
    CL_CHECK(err, "clCreateProgramWithSource");

    err = clBuildProgram(program, 1, &device, "-cl-fast-relaxed-math", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t log_size;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
        std::vector<char> log(log_size);
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log.data(), nullptr);
        std::cerr << "Build Error:\n" << log.data() << "\n";
        exit(1);
    }

    cl_kernel kernel = clCreateKernel(program, "monte_carlo_gbm", &err);
    CL_CHECK(err, "clCreateKernel");

    // ── Allocate Buffers ──────────────────────────────────────────────────
    cl_mem d_mu     = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                     n_stocks * sizeof(float), h_mu.data(),    &err);
    cl_mem d_sigma  = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                     n_stocks * sizeof(float), h_sigma.data(), &err);
    cl_mem d_weight = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                     n_stocks * sizeof(float), h_weight.data(),&err);
    cl_mem d_losses = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY,
                                     n_paths * 2 * sizeof(float), nullptr, &err);

    unsigned long seed_offset = (unsigned long)SEED;

    // ── Set Kernel Arguments ──────────────────────────────────────────────
    clSetKernelArg(kernel, 0, sizeof(cl_mem), &d_mu);
    clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_sigma);
    clSetKernelArg(kernel, 2, sizeof(cl_mem), &d_weight);
    clSetKernelArg(kernel, 3, sizeof(cl_mem), &d_losses);
    clSetKernelArg(kernel, 4, sizeof(int),    &n_stocks);
    clSetKernelArg(kernel, 5, sizeof(float),  &dt);
    clSetKernelArg(kernel, 6, sizeof(int),    &n_paths);
    clSetKernelArg(kernel, 7, sizeof(unsigned long), &seed_offset);

    // ── Launch Kernel ─────────────────────────────────────────────────────
    size_t global_size = n_paths;
    size_t local_size  = 256; // Work-group size (tunable)
    if (global_size % local_size != 0)
        global_size = ((global_size / local_size) + 1) * local_size;

    cl_event kernel_event;
    err = clEnqueueNDRangeKernel(queue, kernel, 1, nullptr,
                                  &global_size, &local_size, 0, nullptr, &kernel_event);
    CL_CHECK(err, "clEnqueueNDRangeKernel");

    // ── Read Results ──────────────────────────────────────────────────────
    std::vector<float> h_losses(n_paths * 2);
    clEnqueueReadBuffer(queue, d_losses, CL_TRUE, 0,
                        n_paths * 2 * sizeof(float), h_losses.data(), 1, &kernel_event, nullptr);
    clFinish(queue);

    // Get GPU kernel execution time
    cl_ulong gpu_start, gpu_end;
    clGetEventProfilingInfo(kernel_event, CL_PROFILING_COMMAND_START,
                            sizeof(gpu_start), &gpu_start, nullptr);
    clGetEventProfilingInfo(kernel_event, CL_PROFILING_COMMAND_END,
                            sizeof(gpu_end), &gpu_end, nullptr);
    double gpu_ms = (gpu_end - gpu_start) / 1e6;

    // ── VaR / ES / Backtest ───────────────────────────────────────────────
    double var = compute_var(h_losses, CONFIDENCE_LEVEL);
    double es  = compute_es(h_losses, var);

    // Kupiec
    int T = h_losses.size(), x = 0;
    for (float l : h_losses) if (l > var) x++;
    double p = 1.0 - CONFIDENCE_LEVEL, ph = (double)x/T;
    double lr = (ph > 0 && ph < 1) ?
        -2.0*(x*std::log(p/ph) + (T-x)*std::log((1-p)/(1-ph))) : 0.0;

    auto t_end = std::chrono::high_resolution_clock::now();
    double total_ms = std::chrono::duration<double,std::milli>(t_end - t_start).count();

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "─── Risk Metrics ───────────────────────────────────────\n";
    std::cout << " VaR  (95%): " << var * 100 << "%\n";
    std::cout << " ES/CVaR:    " << es  * 100 << "%\n";
    std::cout << " Antithetic Variates: ENABLED (in GPU kernel)\n\n";
    std::cout << "─── Kupiec Backtest ─────────────────────────────────────\n";
    std::cout << " Exceptions: " << x << " | LR: " << lr
              << " | " << (lr < 3.841 ? "PASS ✓" : "FAIL ✗") << "\n\n";
    std::cout << "─── Performance ─────────────────────────────────────────\n";
    std::cout << " GPU Kernel:  " << gpu_ms    << " ms\n";
    std::cout << " Total:       " << total_ms  << " ms\n";
    std::cout << " Device:      " << dev_name  << "\n";
    std::cout << "========================================================\n";

    // Cleanup
    clReleaseMemObject(d_mu); clReleaseMemObject(d_sigma);
    clReleaseMemObject(d_weight); clReleaseMemObject(d_losses);
    clReleaseKernel(kernel); clReleaseProgram(program);
    clReleaseCommandQueue(queue); clReleaseContext(ctx);

    std::ofstream out("results/opencl_results.csv", std::ios::app);
    out << n_stocks << "," << n_sims << "," << horizon << ","
        << var << "," << es << "," << total_ms << ",OPENCL\n";
    out.close();

    return 0;
}
