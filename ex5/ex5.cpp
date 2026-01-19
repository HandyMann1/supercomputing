#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>
#include <limits>
#include <string>
#include <omp.h>
#include <cmath>

using namespace std;

std::vector<std::vector<int>> read_matrix_from_file(const std::string& filename) {
    std::ifstream in(filename);
    int n, m;
    in >> n >> m;
    std::vector<std::vector<int>> a(n, std::vector<int>(m));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < m; ++j)
            in >> a[i][j];
    return a;
}

int detect_bandwidth(const std::vector<std::vector<int>>& a) {
    int n = (int)a.size();
    if (n == 0) return 0;
    int m = (int)a[0].size();
    int k = 0;

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < m; ++j) {
            if (a[i][j] != 0) {
                int d = std::abs(i - j);
                if (d > k) k = d;
            }
        }
    }
    return k;
}

int matrix_band_maxmin_serial(const vector<vector<int>>& a, int n, int m, int k) {
    int max_of_row_mins = std::numeric_limits<int>::min();

    for (int i = 0; i < n; ++i) {
        int row_min = std::numeric_limits<int>::max();

        int j_start = std::max(0, i - k);
        int j_end = std::min(m - 1, i + k); 

        for (int j = j_start; j <= j_end; ++j) {
            if (a[i][j] < row_min)
                row_min = a[i][j];
        }

        if (row_min > max_of_row_mins)
            max_of_row_mins = row_min;
    }
    return max_of_row_mins;
}

int matrix_band_maxmin_parallel(const vector<vector<int>>& a, int n, int m, int k) {
    int max_of_row_mins = numeric_limits<int>::min();

#pragma omp parallel for reduction(max:max_of_row_mins)
    for (int i = 0; i < n; ++i) {
        int row_min = numeric_limits<int>::max();
        int j_start = max(0, i - k);
        int j_end = min(m - 1, i + k);

        for (int j = j_start; j <= j_end; ++j) {
            if (a[i][j] < row_min)
                row_min = a[i][j];
        }
        if (row_min > max_of_row_mins)
            max_of_row_mins = row_min;
    }
    return max_of_row_mins;
}


void run_and_record(const string& filename1, ofstream& report, int num_threads) {
    auto a = read_matrix_from_file(filename1);
    if (a.empty() || a[0].empty()) {
        cerr << "Empty matrix: " << filename1 << endl;
        return;
    }

    int n = (int)a.size();
    int m = (int)a[0].size();
    int k = detect_bandwidth(a);

    cout << "Processing " << filename1 << " (n=" << n << ", m=" << m << ", k=" << k << ")" << endl;

    auto start_time = chrono::high_resolution_clock::now();
    int result_serial = matrix_band_maxmin_serial(a, n, m, k);
    auto end_time = chrono::high_resolution_clock::now();
    chrono::duration<double> serial_duration = end_time - start_time;

    start_time = chrono::high_resolution_clock::now();
    int result_parallel = matrix_band_maxmin_parallel(a, n, m, k);  
    end_time = chrono::high_resolution_clock::now();
    chrono::duration<double> parallel_duration = end_time - start_time;

    double speedup = (parallel_duration.count() > 0) ? serial_duration.count() / parallel_duration.count() : 0;

    report << n << "x" << m << ","
        << k << ","
        << serial_duration.count() << ","
        << parallel_duration.count() << ","
        << speedup << "\n";
}

int main() {
    int num_threads = 8;
    omp_set_num_threads(num_threads);
    ofstream report("timing_report_ex5.csv");
    report << "Matrix size,k,Serial Time, Parallel Time, Speedup\n";

    run_and_record("bmat_100x100_3.txt", report, num_threads);
    run_and_record("bmat_100x100_7.txt", report, num_threads);
    run_and_record("bmat_100x100_12.txt", report, num_threads);

    run_and_record("bmat_500x500_3.txt", report, num_threads);
    run_and_record("bmat_500x500_7.txt", report, num_threads);
    run_and_record("bmat_500x500_12.txt", report, num_threads);

    run_and_record("bmat_1000x1000_3.txt", report, num_threads);
    run_and_record("bmat_1000x1000_7.txt", report, num_threads);
    run_and_record("bmat_1000x1000_12.txt", report, num_threads);

    run_and_record("bmat_3000x3000_3.txt", report, num_threads);
    run_and_record("bmat_3000x3000_7.txt", report, num_threads);
    run_and_record("bmat_3000x3000_12.txt", report, num_threads);

    run_and_record("bmat_5000x5000_3.txt", report, num_threads);
    run_and_record("bmat_5000x5000_7.txt", report, num_threads);
    run_and_record("bmat_5000x5000_12.txt", report, num_threads);

    cout << "Benchmarking completed. Results saved to timing_report_ex5.csv" << endl;
    return 0;
}
