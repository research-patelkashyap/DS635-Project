#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

using namespace std;

typedef float v4f __attribute__((vector_size(16)));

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
    size_t worker_count = 4;
    size_t tile_rows = 64;
    size_t tile_cols = 64;
    size_t k_block = 256;
    size_t tiles_per_chunk = 1;
    bool dynamic = false;
    size_t measured_runs = 100;
    size_t warmup_runs = 10;
    constexpr size_t MR = 4;
    constexpr size_t NR = 16;
    constexpr size_t NV = NR / 4;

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

    const size_t row_tiles = n / tile_rows + (n % tile_rows != 0 ? 1 : 0);
    const size_t col_tiles = n / tile_cols + (n % tile_cols != 0 ? 1 : 0);
    const size_t tile_count = row_tiles * col_tiles;
    const size_t chunk_count = tile_count / tiles_per_chunk + (tile_count % tiles_per_chunk != 0 ? 1 : 0);
    atomic<size_t> next_chunk{0};

    vector<double> times;
    times.reserve(measured_runs);

    mutex pool_mutex;

    condition_variable job_available;
    condition_variable job_completed;

    size_t job_generation = 0;
    size_t workers_ready = 0;
    size_t workers_remaining = 0;

    bool stopping = false;

    vector<thread> workers;
    workers.reserve(worker_count);

    for (size_t id = 0; id < worker_count; ++id) {
        workers.emplace_back([&, id] {
            vector<float> packed_a(tile_rows * k_block);
            vector<float> packed_b(k_block * tile_cols);
            size_t seen_generation = 0;
            unique_lock<mutex> lock(pool_mutex);
            ++workers_ready;
            job_completed.notify_one();
            while (true) {
                while (!stopping && job_generation == seen_generation) job_available.wait(lock);
                if (stopping) return;
                seen_generation = job_generation;
                lock.unlock();
                size_t chunk = dynamic ? next_chunk.fetch_add(1, memory_order_relaxed) : id;
                while (chunk < chunk_count) {
                    const size_t first_tile = chunk * tiles_per_chunk;
                    const size_t last_tile = first_tile + min(tiles_per_chunk, tile_count - first_tile);
                    for (size_t tile = first_tile; tile < last_tile; ++tile) {
                        const size_t i0 = (tile / col_tiles) * tile_rows;
                        const size_t j0 = (tile % col_tiles) * tile_cols;
                        const size_t i1 = i0 + min(tile_rows, n - i0);
                        const size_t j1 = j0 + min(tile_cols, n - j0);
                        const size_t row_panels = (i1 - i0 + MR - 1) / MR;
                        const size_t col_panels = (j1 - j0 + NR - 1) / NR;
                        for (size_t i = i0; i < i1; ++i) {
                            fill(C.data() + i * n + j0, C.data() + i * n + j1, 0.0f);
                        }
                        for (size_t k0 = 0; k0 < n; k0 += k_block) {
                            const size_t kc = min(k_block, n - k0);

                            for (size_t ip = 0; ip < row_panels; ++ip) {
                                for (size_t r = 0; r < MR; ++r) {
                                    const size_t row = i0 + ip * MR + r;
                                    float* dst = packed_a.data() + ip * kc * MR + r;
                                    if (row < i1) {
                                        const float* src = A.data() + row * n + k0;
                                        for (size_t k = 0; k < kc; ++k) dst[k * MR] = src[k];
                                    } else {
                                        for (size_t k = 0; k < kc; ++k) dst[k * MR] = 0.0f;
                                    }
                                }
                            }

                            for (size_t jp = 0; jp < col_panels; ++jp) {
                                const size_t col0 = j0 + jp * NR;
                                const size_t width = min(NR, j1 - col0);
                                for (size_t k = 0; k < kc; ++k) {
                                    const float* src = B.data() + (k0 + k) * n + col0;
                                    float* dst = packed_b.data() + (jp * kc + k) * NR;
                                    for (size_t c = 0; c < NR; ++c) dst[c] = c < width ? src[c] : 0.0f;
                                }
                            }

                            for (size_t ip = 0; ip < row_panels; ++ip) {
                                for (size_t jp = 0; jp < col_panels; ++jp) {
                                    v4f acc[MR][NV] = {};
                                    const float* a = packed_a.data() + ip * kc * MR;
                                    const float* b = packed_b.data() + jp * kc * NR;
                                    for (size_t k = 0; k < kc; ++k) {
                                        v4f bv[NV];
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 4
#endif
                                        for (size_t v = 0; v < NV; ++v) memcpy(&bv[v], b + k * NR + v * 4, sizeof(v4f));
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 4
#endif
                                        for (size_t r = 0; r < MR; ++r) {
                                            const float a_rk = a[k * MR + r];
                                            const v4f a_vec = {a_rk, a_rk, a_rk, a_rk};
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 4
#endif
                                            for (size_t v = 0; v < NV; ++v) acc[r][v] += a_vec * bv[v];
                                        }
                                    }
                                    for (size_t r = 0; r < MR; ++r) {
                                        const size_t row = i0 + ip * MR + r;
                                        if (row >= i1) continue;
                                        float* c_row = C.data() + row * n;
                                        for (size_t v = 0; v < NV; ++v) {
                                            for (size_t l = 0; l < 4; ++l) {
                                                const size_t col = j0 + jp * NR + v * 4 + l;
                                                if (col < j1) c_row[col] += acc[r][v][l];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    chunk = dynamic ? next_chunk.fetch_add(1, memory_order_relaxed) : chunk + worker_count;
                }
                lock.lock();
                --workers_remaining;
                if (workers_remaining == 0) job_completed.notify_one();
            }
        });
    }

    {
        unique_lock<mutex> lock(pool_mutex);
        while (workers_ready < worker_count) job_completed.wait(lock);
    }

    bool failed = false;

    cout << fixed << setprecision(6);

    // ===== WARM-UP RUNS + MEASURED RUNS =====
    for (size_t run = 0; run < warmup_runs + measured_runs; ++run) {
        if (run == 0 && warmup_runs > 0) cout << "============ WARMUP RUNS ============" << endl;
        if (run == warmup_runs) cout << "============ MEASURED RUNS ============" << endl;

        fill(C.begin(), C.end(), numeric_limits<float>::quiet_NaN());

        const auto start = chrono::steady_clock::now();

        if (dynamic) next_chunk.store(0, memory_order_relaxed);

        {
            lock_guard<mutex> lock(pool_mutex);
            workers_remaining = worker_count;
            ++job_generation;
        }

        job_available.notify_all();

        {
            unique_lock<mutex> lock(pool_mutex);
            while (workers_remaining != 0) job_completed.wait(lock);
        }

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

        if (!correct) {
            failed = true;
            break;
        }

        const double elapsed_time = chrono::duration<double, milli>(finish - start).count();

        if (run < warmup_runs) {
            cout << "Warm-up run " << run << " | time (ms) = " << elapsed_time << endl;
        } else {
            times.push_back(elapsed_time);
            cout << "Measured run " << (run - warmup_runs) << " | time (ms) = " << elapsed_time << endl;
        }
    }

    {
        lock_guard<mutex> lock(pool_mutex);
        stopping = true;
    }

    job_available.notify_all();

    for (thread& worker : workers) {
        worker.join();
    }

    if (failed) return 1;

    // ===== STATISTICS =====
    vector<double> sorted = times;
    sort(sorted.begin(), sorted.end());

    const size_t count = sorted.size();
    const double mean = accumulate(times.begin(), times.end(), 0.0) / static_cast<double>(count);
    double median = sorted[count / 2];

    if (count % 2 == 0) median = (sorted[count / 2 - 1] + sorted[count / 2]) / 2.0;

    double squared_deviations = 0.0;

    for (const double t : times) squared_deviations += (t - mean) * (t - mean);

    const double stddev = count > 1 ? sqrt(squared_deviations / static_cast<double>(count - 1)) : 0.0;
    const double cv = mean > 0.0 ? 100.0 * stddev / mean : 0.0;

    cout << "============ STATISTICS ============" << endl;
    cout << "Tile (rows x cols): " << tile_rows << " x " << tile_cols << endl;
    cout << "k block: " << k_block << endl;
    cout << "Register micro-tile: " << MR << " x " << NR << endl;
    cout << "Output tiles: " << tile_count << endl;
    cout << "Tiles per scheduling chunk: " << tiles_per_chunk << endl;
    cout << "Scheduling policy: " << (dynamic ? "dynamic" : "static cyclic") << endl;
    cout << "Variant: E_simd_refined" << endl;
    cout << "Matrix dimension: " << n << endl;
    cout << "Logical output elements: " << n * n << endl;
    cout << "CPU workers: " << worker_count << endl;
    cout << "Warm-up runs: " << warmup_runs << endl;
    cout << "Measured runs: " << count << endl;
    cout << "Correctness: PASS (every output, every run)" << endl;
    cout << "Timing scope: persistent-worker dispatch + packing + register-blocked SIMD multiply + scheduling + completion" << endl;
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
