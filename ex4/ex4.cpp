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


int matrix_maxmin_serial(vector<vector<int>>& a, int n, int m) {
    int max_of_row_mins = std::numeric_limits<int>::min();

    for (int i = 0; i < n; ++i) {
        int row_min = std::numeric_limits<int>::max();
        for (int j = 0; j < m; ++j) {
            if (a[i][j] < row_min)
                row_min = a[i][j];
        }
        if (row_min > max_of_row_mins)
            max_of_row_mins = row_min;
    }
    return max_of_row_mins;
}

int matrix_maxmin_parallel(vector<vector<int>>& a, int n, int m) {
    int max_of_row_mins = std::numeric_limits<int>::min();

#pragma omp parallel
    {
        int local_max = std::numeric_limits<int>::min();

#pragma omp for
        for (int i = 0; i < n; ++i) {
            int row_min = std::numeric_limits<int>::max();
            for (int j = 0; j < m; ++j) {
                if (a[i][j] < row_min)
                    row_min = a[i][j];
            }
            if (row_min > local_max)
                local_max = row_min;
        }

#pragma omp critical
        {
            if (local_max > max_of_row_mins)
                max_of_row_mins = local_max;
        }
        
    }
    return max_of_row_mins;
}



void run_and_record(const string& filename1, ofstream& report, int num_threads) {
    auto a = read_matrix_from_file(filename1);
    int n = (int)a.size();
    int m = (int)a[0].size();

    auto start_time = chrono::high_resolution_clock::now();
    int result_serial = matrix_maxmin_serial(a, n, m);
    auto end_time = chrono::high_resolution_clock::now();
    chrono::duration<double> serial_duration = end_time - start_time;

    start_time = chrono::high_resolution_clock::now();
    int result_parallel = matrix_maxmin_parallel(a, n, m);
    end_time = chrono::high_resolution_clock::now();
    chrono::duration<double> parallel_duration = end_time - start_time;


    report << n << "x" << m << ","
        << serial_duration.count() << ","
        << parallel_duration.count() << ","
        << (parallel_duration.count() > 0 ? serial_duration.count() / parallel_duration.count() : 0.0)
        << "\n";
}



int main() {
    int num_threads = 8;
    omp_set_num_threads(num_threads);
    ofstream report("timing_report_ex4.csv");
    report << "Matrix size, Serial Time, Parallel Time, Speedup\n";

    run_and_record("mat_100x100.txt", report, num_threads);
    run_and_record("mat_500x500.txt", report, num_threads);
    run_and_record("mat_1000x1000.txt", report, num_threads);
    run_and_record("mat_3000x3000.txt", report, num_threads);
    run_and_record("mat_5000x5000.txt", report, num_threads);

    cout << "Benchmarking completed. Results saved to timing_report_ex4.csv" << endl;
    return 0;
}