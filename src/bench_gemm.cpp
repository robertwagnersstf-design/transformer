// Vergleicht die alte gemm-Schleife mit gemm_kernel: Laufzeit und Abweichung.
// Build im Projektroot:
//   g++ -O3 -march=native -fopenmp -std=c++17 -Isrc src/bench_gemm.cpp src/linear_algebra/matrix.cpp -o bench_gemm && ./bench_gemm
#include "linear_algebra/matrix.h"
#include <chrono>

static void gemm_old(const Matrix& a, const Matrix& b, Matrix& target) {
    #pragma omp parallel for
    for(size_t i = 0; i < a.rows; i++ ) {
        for(size_t k = 0; k < b.cols; k++ ) {
            float val_c = 0;
            for(size_t j = 0; j < a.cols; j++ ) val_c += a(i, j) * b(j, k);
            target(i, k) = val_c;
        }
    }
}

static Matrix random_matrix(size_t r, size_t c) {
    Matrix m(r, c);
    std::mt19937 g(7);
    std::normal_distribution<float> n(0, 1);
    for(size_t i = 0; i < r; i++) for(size_t j = 0; j < c; j++) m(i, j) = n(g);
    return m;
}

template<class F> static double ms(F f, int reps) {
    auto t0 = std::chrono::steady_clock::now();
    for(int r = 0; r < reps; r++) f();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
}

static void bench(const char* name, Matrix a, Matrix b, int reps) {
    Matrix t_old(a.rows, b.cols), t_new(a.rows, b.cols);
    double t1 = ms([&]{ gemm_old(a, b, t_old); }, reps);
    double t2 = ms([&]{ Matrix::gemm(a, b, t_new); }, reps);
    float diff = 0.f;
    for(size_t i = 0; i < t_old.rows; i++) for(size_t j = 0; j < t_old.cols; j++)
        diff = std::max(diff, std::fabs(t_old(i, j) - t_new(i, j)));
    printf("%-34s alt %8.3f ms   neu %8.3f ms   Faktor %5.1f   max. Abw. %.1e\n", name, t1, t2, t1 / t2, diff);
}

int main() {
    const size_t S = 128, D = 192, V = 6000, H = 32;
    bench("X * W          (128x192 * 192x192)", random_matrix(S, D), random_matrix(D, D), 50);
    bench("FFN            (128x192 * 192x768)", random_matrix(S, D), random_matrix(D, 4 * D), 20);
    bench("FFN zurueck    (128x768 * 192x768^T)", random_matrix(S, 4 * D), random_matrix(D, 4 * D).transpose(), 20);
    bench("LM-Head        (128x192 * 6000x192^T)", random_matrix(S, D), random_matrix(V, D).transpose(), 3);
    bench("dEmbedding     (128x6000^T * 128x192)", random_matrix(S, V).transpose(), random_matrix(S, D), 3);
    bench("Q * K^T        (128x32 * 128x32^T)", random_matrix(S, H), random_matrix(S, H).transpose(), 200);
}