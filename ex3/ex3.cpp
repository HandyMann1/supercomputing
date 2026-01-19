#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>
#include <limits>
#include <string>
#include <omp.h>
#include <cmath>

using namespace std;

double f(double x) {
    return std::sin(x);
}

double rectangle_integral(double a, double b, int N) {
    double h = (b - a) / N;
    double sum = 0;
    for (int i = 0; i < N; ++i) {
        double x = a + i * h;
        sum += f(x) * h;
    }
    return sum;
}

double rectangle_integral_parallel(double a, double b, int N) {
    double h = (b - a) / N;
    double sum = 0;
#pragma omp parallel for reduction(+:sum)
    for (int i = 0; i < N; ++i) {
        double x = a + i * h;
        sum += f(x) * h;
    }
    return sum;
}



void run_and_record(ofstream& report, int num_threads) {
    double a = 0.0;
    double b = 3.141592653589793; // более точное значение π
    int N = 1000;

    for (int i = 0; i < 5; ++i) {
        if (i > 0) N *= 10; 

        auto start_time = chrono::high_resolution_clock::now();
        double result_serial = rectangle_integral(a, b, N);
        auto end_time = chrono::high_resolution_clock::now();
        chrono::duration<double> serial_duration = end_time - start_time;

        start_time = chrono::high_resolution_clock::now();
        double result_parallel = rectangle_integral_parallel(a, b, N);
        end_time = chrono::high_resolution_clock::now();
        chrono::duration<double> parallel_duration = end_time - start_time;

        double speedup = serial_duration.count() / parallel_duration.count();

        report << N << ","
            << serial_duration.count() << ","
            << parallel_duration.count() << ","
            << speedup << "\n";
    }
}

int main() {
    int num_threads = 8;
    omp_set_num_threads(num_threads);
    ofstream report("timing_report_ex3.csv");
    report << "Number of rectangles ,Serial Time,Parallel Time, Speedup\n";

    run_and_record(report, num_threads);
    

    cout << "Benchmarking completed. Results saved to timing_report_ex3.csv" << endl;
    return 0;
}
