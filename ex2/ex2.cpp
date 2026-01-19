#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>
#include <limits>
#include <string>
#include <omp.h>

using namespace std;

vector<int> read_vector_from_file(const string& filename) {
    vector<int> vec;
    ifstream in(filename);
    int val;
    while (in >> val) {
        vec.push_back(val);
    }
    return vec;
}

int scalar_product_serial(const std::vector<int>& a, const std::vector<int>& b) {
    if (a.size() != b.size()) {
        std::cerr << "Vectors must have the same length" << std::endl;
        return 0;
    }
    int result = 0;
    for (size_t i = 0; i < a.size(); i++) {
        result += a[i] * b[i];
    }
    return result;
}

int scalar_product_parallel(const std::vector<int>& a, const std::vector<int>& b) {
    if (a.size() != b.size()) {
        std::cerr << "Vectors must have the same length" << std::endl;
        return 0;
    }
    int result = 0;
#pragma omp parallel for reduction(+:result)
    for (size_t i = 0; i < a.size(); i++) {
        result += a[i] * b[i];
    }
    return result;
}



void run_and_record(const string& filename1, const string& filename2, ofstream& report, int num_threads) {
    auto vec1 = read_vector_from_file(filename1);
    auto vec2 = read_vector_from_file(filename2);

    // Последовательное выполнение
    auto start_time = chrono::high_resolution_clock::now();
    int result_serial = scalar_product_serial(vec1, vec2);
    auto end_time = chrono::high_resolution_clock::now();
    double serial_duration = chrono::duration<double>(end_time - start_time).count();

    // Параллельное выполнение
    start_time = chrono::high_resolution_clock::now();
    int result_parallel = scalar_product_parallel(vec1, vec2);
    end_time = chrono::high_resolution_clock::now();
    double parallel_duration = chrono::duration<double>(end_time - start_time).count();

    double speedup = (parallel_duration > 0) ? serial_duration / parallel_duration : 0.0;

    report << vec1.size() << ","
        << serial_duration << ","
        << parallel_duration << ","
        << speedup
        << endl;
}

int main() {
    int num_threads = 8;
    omp_set_num_threads(num_threads);
    ofstream report("timing_report_ex2.csv");
    report << "Vector Size,Serial Time,Parallel Time, Speedup with reduction\n";

    run_and_record("1arr_1000.txt", "2arr_1000.txt", report, num_threads);
    run_and_record("1arr_10000.txt","2arr_10000.txt", report, num_threads);
    run_and_record("1arr_100000.txt", "2arr_100000.txt", report, num_threads);
    run_and_record("1arr_1000000.txt", "2arr_1000000.txt", report, num_threads);
    run_and_record("1arr_10000000.txt", "2arr_10000000.txt", report, num_threads);

    cout << "Benchmarking completed. Results saved to timing_report_ex2.csv" << endl;
    return 0;
}
