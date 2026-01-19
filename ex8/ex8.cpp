#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>
#include <random>
#include <omp.h>
#include <cmath>

using namespace std;

void read_vectors_serial(vector<vector<double>>& A,
    vector<vector<double>>& B,
    int num_vectors, int len)
{
    mt19937_64 rng(42);
    uniform_real_distribution<double> dist(-1.0, 1.0);

    A.resize(num_vectors, vector<double>(len));
    B.resize(num_vectors, vector<double>(len));

    for (int i = 0; i < num_vectors; ++i) {
        for (int j = 0; j < len; ++j) {
            A[i][j] = dist(rng);
            B[i][j] = dist(rng);
        }
    }
}

void read_vectors_parallel(vector<vector<double>>& A,
    vector<vector<double>>& B,
    int num_vectors, int len)
{
    mt19937_64 rng(42);
    uniform_real_distribution<double> dist(-1.0, 1.0);

    A.resize(num_vectors, vector<double>(len));
    B.resize(num_vectors, vector<double>(len));

#pragma omp parallel
    {
        mt19937_64 local_rng(42 + omp_get_thread_num()); 
        uniform_real_distribution<double> local_dist(-1.0, 1.0);

#pragma omp for schedule(static)
        for (int i = 0; i < num_vectors; ++i) {
            for (int j = 0; j < len; ++j) {
                A[i][j] = local_dist(local_rng);
                B[i][j] = local_dist(local_rng);
            }
        }
    }
}

void compute_dots_parallel(const vector<vector<double>>& A,
    const vector<vector<double>>& B,
    vector<double>& dots)
{
    int n = (int)A.size();
    int m = (int)A[0].size();
    dots.resize(n);

#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int j = 0; j < m; ++j) {
            s += A[i][j] * B[i][j];
        }
        dots[i] = s;
    }
}

void compute_dots_serial(const vector<vector<double>>& A,
    const vector<vector<double>>& B,
    vector<double>& dots)
{
    int n = (int)A.size();
    int m = (int)A[0].size();
    dots.resize(n);

    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int j = 0; j < m; ++j) {
            s += A[i][j] * B[i][j];
        }
        dots[i] = s;
    }
}

int main() {
    int num_threads = 8;
    omp_set_num_threads(num_threads);

    vector<pair<int, int>> sizes = {
        {1000,  100},
        {5000,  200},
        {10000, 500},
        {20000, 1000},
        {20000, 5000},
    };

    ofstream report("timing_report_ex8.csv");
    report << "NumVectors,VecLen,Mode,Time(s)\n";

    for (auto cfg : sizes) {
        int num_vectors = cfg.first;
        int len = cfg.second;

        cout << "\n=== Vectors: " << num_vectors
            << ", length: " << len << " ===\n";

        vector<vector<double>> A_serial, B_serial;
        vector<vector<double>> A_parallel, B_parallel;
        vector<double> dots_serial, dots_parallel;

        auto start_full_serial = chrono::high_resolution_clock::now();
        read_vectors_serial(A_serial, B_serial, num_vectors, len); 
        compute_dots_serial(A_serial, B_serial, dots_serial);
        auto end_full_serial = chrono::high_resolution_clock::now();
        double t_full_serial = chrono::duration<double>(end_full_serial - start_full_serial).count();
        cout << "Serial: " << t_full_serial << " s\n";
        report << num_vectors << "," << len << ",serial," << t_full_serial << "\n";

        auto start_full_parallel = chrono::high_resolution_clock::now();
        read_vectors_parallel(A_parallel, B_parallel, num_vectors, len);
        compute_dots_parallel(A_parallel, B_parallel, dots_parallel);
        auto end_full_parallel = chrono::high_resolution_clock::now();
        double t_full_parallel = chrono::duration<double>(end_full_parallel - start_full_parallel).count();
        cout << "Parallel: " << t_full_parallel << " s\n";
        cout << "speedup: " << t_full_serial / t_full_parallel << "x\n";
        report << num_vectors << "," << len << ",parallel," << t_full_parallel << "\n";

        double max_diff = 0.0;
        int n_check = min((int)dots_serial.size(), (int)dots_parallel.size());
        for (int i = 0; i < n_check; ++i) {
            max_diff = max(max_diff, fabs(dots_serial[i] - dots_parallel[i]));
        }
        cout << "Max diff: " << scientific << max_diff << "\n";
    }

    cout << "\nResults saved to timing_report_ex8.csv\n";
    return 0;
}
