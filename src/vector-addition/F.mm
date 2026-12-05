#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

using namespace std;

int main() {
    
    @autoreleasepool {

        // ===== SETTINGS =====
        // 100
        // 1000
        // 10'000
        // 1'00'000
        // 10'00'000
        // 1'00'00'000
        size_t n = 100;
        size_t measured_runs = 100;
        size_t warmup_runs = 10;
        size_t requested_group = 256;
        bool explicit_group = false;

        // ===== ALLOCATE AND INITIALIZE DATA =====
        vector<float> A(n);
        vector<float> B(n);
        vector<float> C(n);
        
        for (size_t i = 0; i < n; ++i) {
            const float value = static_cast<float>(i % 1024);
            A[i] = value;
            B[i] = 2.0f * value;
        }

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();        

        if (device == nil) {
            cout << "No Metal GPU is available." << endl;
            return 1;
        }

        const size_t bytes = n * sizeof(float);

        if (bytes > device.maxBufferLength) {
            cout << "n exceeds this GPU's maximum buffer length." << endl;
            return 1;
        }

        const char* shader_source = R"metal(
#include <metal_stdlib>
using namespace metal;

kernel void vector_add(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i < n) {
        C[i] = A[i] + B[i];
    }
}
)metal";
        
        NSError* error = nil;

        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];

#pragma clang diagnostic push
        
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        
        options.fastMathEnabled = NO;
        
#pragma clang diagnostic pop
        
        id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:shader_source]
                                                      options:options
                                                        error:&error];

        if (library == nil) {
            cout << "Metal shader compilation failed: "
                 << (error ? [[error localizedDescription] UTF8String] : "unknown") << endl;
            return 1;            
        }

        id<MTLFunction> function = [library newFunctionWithName:@"vector_add"];
        
        if (function == nil) {    
            cout << "Metal vector_add function was not found." << endl;
            return 1;
        }

        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];

        if (pipeline == nil) {
            cout << "Metal pipeline creation failed: "
                 << (error ? [[error localizedDescription] UTF8String] : "unknown") << endl;
            return 1;
        }

        const NSUInteger max_group = min(pipeline.maxTotalThreadsPerThreadgroup, device.maxThreadsPerThreadgroup.width);

        if (explicit_group && requested_group > max_group) {
            cout << "Requested threadgroup size exceeds the limit " << max_group << "." << endl;
            return 1;
        }

        const NSUInteger group_size = min(static_cast<NSUInteger>(requested_group), max_group);
        const NSUInteger group_count = n / group_size + (n % group_size != 0 ? 1 : 0);
        

        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLBuffer> gpu_a = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> gpu_b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> gpu_c = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        

        if (queue == nil || gpu_a == nil || gpu_b == nil || gpu_c == nil) {
            cout << "Could not allocate the Metal queue or buffers." << endl;
            return 1;
        }

        memcpy(gpu_a.contents, A.data(), bytes);
        memcpy(gpu_b.contents, B.data(), bytes);
    
        float* gpu_output = static_cast<float*>(gpu_c.contents);
        const uint32_t gpu_n = static_cast<uint32_t>(n);
        
        vector<double> gpu_times;
        vector<double> resident_times;
        vector<double> end_to_end_times;
        gpu_times.reserve(measured_runs);
        resident_times.reserve(measured_runs);
        end_to_end_times.reserve(measured_runs);
        
        cout << fixed << setprecision(6);
        
        for (int scenario = 0; scenario < 2; ++scenario) {    
            const bool copies = scenario == 1;
            
            cout << "############ SCENARIO " << (copies ? "END-TO-END (with copies)" : "RESIDENT INPUTS")
                 << " ############" << endl;

            // ===== WARM-UP RUNS + MEASURED RUNS =====
            for (size_t run = 0; run < warmup_runs + measured_runs; ++run) {
                @autoreleasepool {
                    if (run == 0 && warmup_runs > 0) cout << "============ WARMUP RUNS ============" << endl;
                    if (run == warmup_runs) cout << "============ MEASURED RUNS ============" << endl;
                
                    fill_n(gpu_output, n, numeric_limits<float>::quiet_NaN());
                
                    const auto start = chrono::steady_clock::now();
                    
                    if (copies) {    
                        memcpy(gpu_a.contents, A.data(), bytes);
                        memcpy(gpu_b.contents, B.data(), bytes);
                    }

                    id<MTLCommandBuffer> command = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];

                    if (command == nil || encoder == nil) {
                        cout << "Could not create a command buffer or encoder." << endl;
                        return 1;
                    }

                    [encoder setComputePipelineState:pipeline];
                    [encoder setBuffer:gpu_a offset:0 atIndex:0];
                    [encoder setBuffer:gpu_b offset:0 atIndex:1];
                    [encoder setBuffer:gpu_c offset:0 atIndex:2];
                    [encoder setBytes:&gpu_n length:sizeof(gpu_n) atIndex:3];
                    [encoder dispatchThreadgroups:MTLSizeMake(group_count, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(group_size, 1, 1)];
                    [encoder endEncoding];
                    
                    [command commit];
                    [command waitUntilCompleted];

                    if (command.status != MTLCommandBufferStatusCompleted) {
                        cout << "GPU command failed." << endl;
                        return 1;
                    }

                    if (copies) memcpy(C.data(), gpu_output, bytes);
                    
                    const auto finish = chrono::steady_clock::now();
                    
                    const float* checked = copies ? C.data() : gpu_output;
                    
                    for (size_t i = 0; i < n; ++i) {
                        const float expected = static_cast<float>(3 * (i % 1024));
                        
                        if (checked[i] != expected) {                            
                            cout << "Incorrect output at index " << i << endl;
                            return 1;
                        }
                    }

                    const double host_ms = chrono::duration<double, milli>(finish - start).count();
                    const double gpu_start = command.GPUStartTime;
                    const double gpu_end = command.GPUEndTime;
                    const bool gpu_valid = isfinite(gpu_start) && isfinite(gpu_end) && gpu_start > 0.0 && gpu_end >= gpu_start;
                    const double gpu_ms = gpu_valid ? 1000.0 * (gpu_end - gpu_start) : 0.0;
                    
                    if (run >= warmup_runs && !copies) resident_times.push_back(host_ms);
                    if (run >= warmup_runs && !copies && gpu_valid) gpu_times.push_back(gpu_ms);
                    if (run >= warmup_runs && copies) end_to_end_times.push_back(host_ms);
                    
                    cout << (run < warmup_runs ? "Warm-up run " : "Measured run ")
                         << (run < warmup_runs ? run : run - warmup_runs)
                         << " | host time (ms) = " << host_ms
                         << " | GPU interval (ms) = " << (gpu_valid ? to_string(gpu_ms) : string("n/a")) << endl;
                    
                }
            }
        }

        // ===== STATISTICS =====
        cout << "============ STATISTICS ============" << endl;        
        cout << "Metal device: " << [device.name UTF8String] << endl;
        cout << "Unified memory: " << (device.hasUnifiedMemory ? "yes" : "no") << endl;
        cout << "GPU threads/group: " << group_size << endl;
        cout << "Pipeline SIMD-group width: " << pipeline.threadExecutionWidth << endl;
        cout << "Storage mode: shared" << endl;
        cout << "Correctness: PASS (both scenarios, all outputs, all runs)" << endl;

        for (int series = 0; series < 3; ++series) {
            const vector<double>& times = series == 0 ? gpu_times : (series == 1 ? resident_times : end_to_end_times);
            
            const char* variant = series == 0 ? "F GPU interval" : (series == 1 ? "F resident host" : "F end-to-end host");
            const char* scope = series == 0 ? "GPU command-buffer execution interval"
                              : (series == 1 ? "resident-input host dispatch-to-completion"
                                             : "input copies + dispatch + wait + output copy");
            
            if (times.size() != measured_runs) {  
                cout << "GPU timestamps unavailable; interval summary omitted." << endl;
                continue;
            }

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
            
            cout << endl << "Variant: " << variant << endl;
            cout << "Number of elements: " << n << endl;
            cout << "Logical work items: " << n << endl;
            cout << "Execution workers: GPU" << endl;
            cout << "Warm-up runs: " << warmup_runs << endl;
            cout << "Measured runs: " << count << endl;
            cout << "Correctness: PASS (every output, every run)" << endl;
            cout << "Timing scope: " << scope << endl;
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
        }

        return 0;
    }
}
