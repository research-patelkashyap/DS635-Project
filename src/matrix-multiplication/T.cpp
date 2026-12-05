#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

using namespace std;

int main() {

    // ===== SETTINGS =====
    // 32
    // 64
    // 128
    // 256
    // 512
    // 1024
    // 2048
    size_t n = 32;
    size_t measured_runs = 100;
    size_t warmup_runs = 10;

    // ===== ALLOCATE AND INITIALIZE DATA =====
    vector<float> A(n * n);
    vector<float> B(n * n);
    vector<float> C(n * n);

    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            A[i * n + j] = static_cast<float>(static_cast<int>(((i * 37) ^ (j * 13) ^ ((i * j) % 19)) % 9) - 4);
            B[i * n + j] = static_cast<float>(static_cast<int>(((i * 11) ^ (j * 23) ^ ((i + j) % 17)) % 9) - 4);
        }
    }

    vector<float> B_transposed(n * n);

    for (size_t k = 0; k < n; ++k) {
        for (size_t j = 0; j < n; ++j) {
            B_transposed[j * n + k] = B[k * n + j];
        }
    }

    vector<double> reference(n * n);

    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double sum = 0.0;

            for (size_t k = 0; k < n; ++k) {
                sum += static_cast<double>(A[i * n + k]) * static_cast<double>(B_transposed[j * n + k]);
            }

            reference[i * n + j] = sum;
        }
    }

    vector<double> times;
    times.reserve(measured_runs);

    cout << fixed << setprecision(6);

    // ===== WARM-UP RUNS + MEASURED RUNS =====
    for (size_t run = 0; run < warmup_runs + measured_runs; ++run) {
        if (run == 0 && warmup_runs > 0)
            cout << "============ WARMUP RUNS ============" << endl;

        if (run == warmup_runs)
            cout << "============ MEASURED RUNS ============" << endl;

        fill(C.begin(), C.end(), numeric_limits<float>::quiet_NaN());

        const auto start = chrono::steady_clock::now();

        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    static_cast<int>(n), static_cast<int>(n), static_cast<int>(n),
                    1.0f, A.data(), static_cast<int>(n),
                    B.data(), static_cast<int>(n),
                    0.0f, C.data(), static_cast<int>(n));

        const auto finish = chrono::steady_clock::now();

        bool correct = true;

        for (size_t index = 0; index < n * n; ++index) {
            const double actual = C[index];
            const double expected = reference[index];
            const double tolerance = 1e-4 + 1e-5 * fabs(expected);

            if (!isfinite(actual) || fabs(actual - expected) > tolerance) {
                cout << "Incorrect output at row " << index / n << ", column " << index % n << endl;
                correct = false;
                break;
            }
        }

        if (!correct)
            return 1;

        const double elapsed_time = chrono::duration<double, milli>(finish - start).count();

        if (run < warmup_runs) {
            cout << "Warm-up run " << run << " | time (ms) = " << elapsed_time << endl;
        } else {
            times.push_back(elapsed_time);
            cout << "Measured run " << (run - warmup_runs) << " | time (ms) = " << elapsed_time << endl;
        }
    }

    // ===== STATISTICS =====
    vector<double> sorted = times;
    sort(sorted.begin(), sorted.end());

    const size_t count = sorted.size();
    const double mean = accumulate(times.begin(), times.end(), 0.0) / static_cast<double>(count);
    double median = sorted[count / 2];

    if (count % 2 == 0)
        median = (sorted[count / 2 - 1] + sorted[count / 2]) / 2.0;

    double squared_deviations = 0.0;

    for (const double t : times)
        squared_deviations += (t - mean) * (t - mean);

    const double stddev = count > 1 ? sqrt(squared_deviations / static_cast<double>(count - 1)) : 0.0;
    const double cv = mean > 0.0 ? 100.0 * stddev / mean : 0.0;

    cout << "============ STATISTICS ============" << endl;
    const char *thread_setting = getenv("VECLIB_MAXIMUM_THREADS");
    cout << "VECLIB_MAXIMUM_THREADS: " << (thread_setting ? thread_setting : "not set") << endl;
    cout << "Variant: Tuned Accelerate BLAS" << endl;
    cout << "Matrix dimension: " << n << endl;
    cout << "Logical output elements: " << n * n << endl;
    cout << "Execution workers: library controlled; not a fixed worker-count experiment" << endl;
    cout << "Warm-up runs: " << warmup_runs << endl;
    cout << "Measured runs: " << count << endl;
    cout << "Correctness: PASS (every output, every run)" << endl;
    cout << "Timing scope: preallocated CPU SGEMM" << endl;
    cout << "Minimum (ms): " << sorted.front() << endl;
    cout << "Median (ms): " << median << endl;
    cout << "Mean (ms): " << mean << endl;
    cout << "Maximum (ms): " << sorted.back() << endl;

    if (count > 1) {
        cout << "Sample std dev (ms): " << stddev << endl;
        cout << "Variation, CV (%): " << cv << endl;
    } else {
        cout << "Sample std dev (ms): n/a" << endl;
        cout << "Variation, CV (%): n/a" << endl;
    }

    if (median > 0.0) {
        cout << "Effective useful GFLOP/s: " << 2.0 * n * n * n / (median * 1e6) << endl;
    } else {
        cout << "Effective useful GFLOP/s: n/a" << endl;
    }

    return 0;
}
