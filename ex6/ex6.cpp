#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>
#include <omp.h>
#include <cstdlib>
#include <cmath>

using namespace std;

double unbalanced_work(int i) {
    int work_amount = (i % 10 == 0) ? 1000000 : 10000; // каждая 10-я итерация в 100 раз тяжелее

    double result = 0.0;
    for (int j = 0; j < work_amount; ++j) {
        result += sin(i * 0.001) * cos(j * 0.001);
    }
    return result;
}

void test_schedule(const string& schedule_type, int chunk_size, int num_iterations, ofstream& report) {
    double sum = 0.0;

    auto start = chrono::high_resolution_clock::now();

    if (schedule_type == "static") {
#pragma omp parallel for schedule(static, chunk_size) reduction(+:sum)
        for (int i = 0; i < num_iterations; ++i) {
            sum += unbalanced_work(i);
        }
    }
    else if (schedule_type == "dynamic") {
#pragma omp parallel for schedule(dynamic, chunk_size) reduction(+:sum)
        for (int i = 0; i < num_iterations; ++i) {
            sum += unbalanced_work(i);
        }
    }
    else if (schedule_type == "guided") {
#pragma omp parallel for schedule(guided, chunk_size) reduction(+:sum)
        for (int i = 0; i < num_iterations; ++i) {
            sum += unbalanced_work(i);
        }
    }

    auto end = chrono::high_resolution_clock::now();
    chrono::duration<double> duration = end - start;

    cout << "Schedule: " << schedule_type
        << ", Chunk: " << chunk_size
        << ", Time: " << duration.count() << "s" << endl;

    report << schedule_type << ","
        << chunk_size << ","
        << num_iterations << ","
        << duration.count() << ","
        <<endl;
}

int main() {
    int num_threads = 8;
    omp_set_num_threads(num_threads);

    ofstream report("timing_report_ex6.csv");
    report << "Schedule Type,Chunk Size,Iterations,Time(s)\n";

    vector<int> iteration_counts = { 1000, 5000, 10000 };
    vector<int> chunk_sizes = { 1, 10, 50, 100 };

    cout << "Testing OpenMP schedule types with " << num_threads << " threads\n" << endl;

    for (int iterations : iteration_counts) {
        cout << "\n=== Testing with " << iterations << " iterations ===" << endl;

        // Static schedule с разными chunk size
        for (int chunk : chunk_sizes) {
            test_schedule("static", chunk, iterations, report);
        }

        // Dynamic schedule с разными chunk size
        for (int chunk : chunk_sizes) {
            test_schedule("dynamic", chunk, iterations, report);
        }

        // Guided schedule с разными chunk size
        for (int chunk : chunk_sizes) {
            test_schedule("guided", chunk, iterations, report);
        }
    }

    cout << "\nBenchmarking completed. Results saved to timing_report_ex6.csv" << endl;
    return 0;
}
