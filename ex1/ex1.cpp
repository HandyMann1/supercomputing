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

int min_serial(const vector<int>& vec) {
    int min_val = numeric_limits<int>::max();
    for (int v : vec) {
        if (v < min_val) min_val = v;
    }
    return min_val;
}

int min_parallel(const vector<int>& vec) {
    int min_val = numeric_limits<int>::max();
#pragma omp parallel for reduction(min:min_val)
    for (int i = 0; i < vec.size(); ++i) {
        if (vec[i] < min_val)
            min_val = vec[i];
    }
    return min_val;
}

int min_parallel_noreduction(const std::vector<int>& vec) {
    int min_val = std::numeric_limits<int>::max();
    #pragma omp parallel
    {
        int local_min = std::numeric_limits<int>::max();
    #pragma omp for nowait
        for (int i = 0; i < vec.size(); ++i) {
            if (vec[i] < local_min)
                local_min = vec[i];
        }
    #pragma omp critical
        {
            if (local_min < min_val)
                min_val = local_min;
        }
    }
    return min_val;
}



void run_and_record(const string& filename, ofstream& report, int num_threads) {
    auto vec = read_vector_from_file(filename);

    auto start_time = chrono::high_resolution_clock::now();
    int result_serial = min_serial(vec);
    auto end_time = chrono::high_resolution_clock::now();
    double serial_duration = chrono::duration<double>(end_time - start_time).count();

    start_time = chrono::high_resolution_clock::now();
    int result_parallel = min_parallel(vec);
    end_time = chrono::high_resolution_clock::now();
    double parallel_duration = chrono::duration<double>(end_time - start_time).count();

    start_time = chrono::high_resolution_clock::now();
    int result_parallel_noreduction = min_parallel_noreduction(vec);
    end_time = chrono::high_resolution_clock::now();
    double parallel_noreduction_duration = chrono::duration<double>(end_time - start_time).count();

    double speedup_reduction = (parallel_duration > 0) ? serial_duration / parallel_duration : 0.0;
    double speedup_noreduction = (parallel_noreduction_duration > 0) ? serial_duration / parallel_noreduction_duration : 0.0;

    
        report << vec.size() << ","
        << serial_duration << ","
        << parallel_duration << ","
        << parallel_noreduction_duration << ","
        << speedup_reduction << ","
        << speedup_noreduction
        << endl;
}

int main() {
    int num_threads = 8;
    omp_set_num_threads(num_threads);
    ofstream report("timing_report_ex1.csv");
    report << "Vector Size,Serial Time,Parallel Time, Parallel_noreduction time,Speedup with reduction, Speedup with no reduction\n";

    run_and_record("arr_1000.txt", report, num_threads);
    run_and_record("arr_10000.txt", report, num_threads);
    run_and_record("arr_100000.txt", report, num_threads);
    run_and_record("arr_1000000.txt", report, num_threads);
    run_and_record("arr_10000000.txt", report, num_threads);

    cout << "Benchmarking completed. Results saved to timing_report_ex1.csv" << endl;
    return 0;
}
