#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

using namespace std;

int main() {

    // ===== SETTINGS =====
    // 100
    // 1000
    // 10'000
    // 1'00'000
    // 10'00'000
    // 1'00'00'000
    size_t n = 100;
    size_t worker_count = 4;
    size_t chunk_size = 16384;
    bool dynamic = false;
    size_t measured_runs = 100;
    size_t warmup_runs = 10;

    // ===== ALLOCATE AND INITIALIZE DATA =====
    vector<float> A(n);
    vector<float> B(n);
    vector<float> C(n);

    for (size_t i = 0; i < n; ++i) {
        const float value = static_cast<float>(i % 1024);
        A[i] = value;
        B[i] = 2.0f * value;
    }

    const size_t chunk_count = n / chunk_size + (n % chunk_size != 0 ? 1 : 0);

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
                    const size_t first = chunk * chunk_size;
                    const size_t last = first + min(chunk_size, n - first);

#if defined(__clang__)
#pragma clang loop vectorize(enable)

#elif defined(__GNUC__)
#pragma GCC ivdep

#endif
                    for (size_t i = first; i < last; ++i) {
                        C[i] = A[i] + B[i];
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

        while (workers_ready < worker_count)
            job_completed.wait(lock);
    }

    bool failed = false;

    cout << fixed << setprecision(6);

    // ===== WARM-UP RUNS + MEASURED RUNS =====
    for (size_t run = 0; run < warmup_runs + measured_runs; ++run) {
        if (run == 0 && warmup_runs > 0)
            cout << "============ WARMUP RUNS ============" << endl;

        if (run == warmup_runs)
            cout << "============ MEASURED RUNS ============" << endl;

        fill(C.begin(), C.end(), numeric_limits<float>::quiet_NaN());

        const auto start = chrono::steady_clock::now();

        if (dynamic)
            next_chunk.store(0, memory_order_relaxed);

        {
            lock_guard<mutex> lock(pool_mutex);
            workers_remaining = worker_count;
            ++job_generation;
        }

        job_available.notify_all();

        {
            unique_lock<mutex> lock(pool_mutex);

            while (workers_remaining != 0)
                job_completed.wait(lock);
        }

        const auto finish = chrono::steady_clock::now();

        bool correct = true;

        for (size_t i = 0; i < n; ++i) {
            const float expected = static_cast<float>(3 * (i % 1024));

            if (C[i] != expected) {
                cout << "Incorrect output at index " << i << endl;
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

    for (thread &worker : workers) {
        worker.join();
    }

    if (failed)
        return 1;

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
    cout << "Chunk size (elements): " << chunk_size << endl;
    cout << "Chunks per trial: " << chunk_count << endl;
    cout << "Scheduling policy: " << (dynamic ? "dynamic" : "static cyclic") << endl;
    cout << "Variant: E_simd" << endl;
    cout << "Number of elements: " << n << endl;
    cout << "Logical work items: " << n << endl;
    cout << "CPU workers: " << worker_count << endl;
    cout << "Warm-up runs: " << warmup_runs << endl;
    cout << "Measured runs: " << count << endl;
    cout << "Correctness: PASS (every output, every run)" << endl;
    cout << "Timing scope: persistent-worker dispatch + chunk scheduling + addition + completion" << endl;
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
        cout << "Throughput (million elements/s): " << n / (median * 1000.0) << endl;
        cout << "Estimated useful bandwidth (GB/s): " << 12.0 * n / (median * 1e6) << endl;
    } else {
        cout << "Throughput (million elements/s): n/a" << endl;
        cout << "Estimated useful bandwidth (GB/s): n/a" << endl;
    }

    return 0;
}
