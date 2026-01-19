#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>
#include <omp.h>
#include <cmath>

using namespace std;


double reduction_builtin(const vector<double>& data) {
    double sum = 0.0;
#pragma omp parallel for reduction(+:sum)
    for (int i = 0; i < (int)data.size(); ++i) {
        sum += data[i];
    }
    return sum;
}

double reduction_atomic(const vector<double>& data) {
    double sum = 0.0;
#pragma omp parallel for
    for (int i = 0; i < (int)data.size(); ++i) {
#pragma omp atomic
        sum += data[i];
    }
    return sum;
}

double reduction_critical(const vector<double>& data) {
    double sum = 0.0;
#pragma omp parallel for
    for (int i = 0; i < (int)data.size(); ++i) {
#pragma omp critical
        {
            sum += data[i];
        }
    }
    return sum;
}

double reduction_locks(const vector<double>& data) {
    double sum = 0.0;
    omp_lock_t lock;
    omp_init_lock(&lock);

#pragma omp parallel for
    for (int i = 0; i < (int)data.size(); ++i) {
        omp_set_lock(&lock);
        sum += data[i];
        omp_unset_lock(&lock);
    }

    omp_destroy_lock(&lock);
    return sum;
}

double benchmark_method(
    const string& method_name,
    double (*method)(const vector<double>&),
    const vector<double>& data,
    ofstream& report,
    int size)
{
    auto start = chrono::high_resolution_clock::now();
    double result = method(data);
    auto end = chrono::high_resolution_clock::now();
    double t = chrono::duration<double>(end - start).count();

    cout << "N=" << size
        << ", method=" << method_name
        << ", time=" << t << " s"
        << ", result=" << result << endl;

    report << size << "," << method_name << "," << t  << "\n";
    return t;
}

int main() {
    int num_threads = 8;
    omp_set_num_threads(num_threads);

    vector<int> sizes = { 100000, 500000, 1000000, 5000000, 10000000, 50000000 };

    ofstream report("timing_report_ex7.csv");
    report << "Size,Method,Time(s)\n";

    for (int N : sizes) {
        cout << "\n=== Size N = " << N << " ===\n";

        vector<double> data(N);
        for (int i = 0; i < N; ++i) {
            data[i] = sin(i * 0.001) + 1.0;
        }

        benchmark_method("reduction", reduction_builtin, data, report, N);
        benchmark_method("atomic", reduction_atomic, data, report, N);
        benchmark_method("critical", reduction_critical, data, report, N);
        benchmark_method("locks", reduction_locks, data, report, N);
    }

    cout << "\nBenchmarking completed. Results saved to timing_report_ex7.csv\n";
    return 0;
}
