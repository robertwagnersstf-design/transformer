#ifndef MATRIX_H
#define MATRIX_H

#include <vector>
#include <iostream>
#include <fstream>
#include <random>
#include <memory>
#include "../consts.h"
#include <array>
#include <cmath>
#include <iomanip>
#include <omp.h>

#define statistics_block std::vector<std::array<float,2 >> 

class Matrix {
public:
    size_t rows, cols, stride, offset;
    std::shared_ptr<std::vector<float>> data;
    bool transposed;
    
    Matrix(size_t r, size_t c, bool initialize = false);
    Matrix();

    // Zugriff via m(row, col)
    float& operator()(size_t r, size_t c);

    const float& operator()(size_t r, size_t c) const;

    const Matrix  operator  * (const Matrix& m );
    const Matrix  operator  * (float k   );
    const Matrix& operator  *=(float k   );
    const Matrix& operator  +=(const Matrix& m  );
    const Matrix& operator  -=(const Matrix& m  );
    const Matrix& operator  ! ();
    const Matrix& transpose();

    void col_sums(Matrix& m);

    const Matrix slice  (const size_t row_start, const size_t col_start, const size_t rows, const size_t cols );
    void deslice(const size_t row_start, const size_t col_start, Matrix& slice );

    void activate_relu( Matrix& m);
    void leaky_relu_backward(Matrix& dX);

    void layer_norm( Matrix& m, Matrix & beta, Matrix & gamma, std::vector<float>& means, std::vector<float>& inv_devs);
    void layer_norm_backward( Matrix& g, Matrix& m, std::vector<float>& means, std::vector<float>& inv_devs,Matrix & gamma);

    void ms_softmax( Matrix& m);
    void ms_softmax( );
    void ms_softmax_backward(const Matrix& dX, Matrix& dY);

    void print(std::string label = "Matrix");   

    void xavier_init();
    void he_init();
    void embedding_init(float sigma = 0.02f);
    void zero_init();
    void value_init(float val);
    void positional_encoding_init( );
    void clip_gradients();

    float squared_sum();

    Matrix copy();
    Matrix copy(Matrix& m);

    std::vector<float> get_row(size_t row); 

    void set_row(size_t row, float value);
    void reinit(size_t rows, size_t cols);
    void save(std::ostream& out);
    void load(std::istream& in);
    
    // static stuff
    static void gemm(const Matrix& a, const Matrix& b, Matrix& target ) {
        if ( a.cols != b.rows       || 
            target.rows != a.rows || 
            target.cols != b.cols ) {
            throw std::runtime_error("Dimension mismatch in gemm");
        }
        gemm_kernel(a, b, target, false);
    }

    static void gemm_accum(const Matrix& a, const Matrix& b, Matrix& target ) {
        if ( a.cols != b.rows       || 
            target.rows != a.rows || 
            target.cols != b.cols ) {
            throw std::runtime_error("Dimension mismatch in gemm_accum");
        }
        gemm_kernel(a, b, target, true);
    }

    // Zeilen-/Spaltenschritt im Speicher, Transposition einmal aufgeloest
    const float* base() const { return this -> data -> data() + this -> offset; }
    float*       base()       { return this -> data -> data() + this -> offset; }
    size_t row_step() const { return this -> transposed ? 1 : this -> stride; }
    size_t col_step() const { return this -> transposed ? this -> stride : 1; }

    static void gemm_kernel(const Matrix& a, const Matrix& b, Matrix& target, bool accum ) {
        const float* A = a.base();
        const float* B = b.base();
        float*       T = target.base();
        const size_t ar = a.row_step(), ac = a.col_step();
        const size_t br = b.row_step(), bc = b.col_step();
        const size_t tr = target.row_step(), tc = target.col_step();
        const size_t M = a.rows, K = a.cols, N = b.cols;

        if (bc == 1 && tc == 1) {
            // Zeilen von b und target liegen zusammenhaengend: target(i,:) += a(i,j) * b(j,:)
            #pragma omp parallel for
            for(size_t i = 0; i < M; i++ ) {
                float* __restrict__ t = T + i * tr;
                if (!accum) for(size_t n = 0; n < N; n++ ) t[n] = 0.f;
                for(size_t j = 0; j < K; j++ ) {
                    const float aij = A[i * ar + j * ac];
                    const float* __restrict__ brow = B + j * br;
                    #pragma omp simd
                    for(size_t n = 0; n < N; n++ ) t[n] += aij * brow[n];
                }
            }
        } else if (br == 1 && ac == 1) {
            // Spalten von b und Zeilen von a liegen zusammenhaengend: Skalarprodukte
            #pragma omp parallel for
            for(size_t i = 0; i < M; i++ ) {
                const float* __restrict__ arow = A + i * ar;
                for(size_t n = 0; n < N; n++ ) {
                    const float* __restrict__ bcol = B + n * bc;
                    float sum = 0.f;
                    #pragma omp simd reduction(+:sum)
                    for(size_t j = 0; j < K; j++ ) sum += arow[j] * bcol[j];
                    float& t = T[i * tr + n * tc];
                    t = accum ? t + sum : sum;
                }
            }
        } else {
            #pragma omp parallel for
            for(size_t i = 0; i < M; i++ ) {
                for(size_t n = 0; n < N; n++ ) {
                    float sum = 0.f;
                    for(size_t j = 0; j < K; j++ ) sum += A[i * ar + j * ac] * B[j * br + n * bc];
                    float& t = T[i * tr + n * tc];
                    t = accum ? t + sum : sum;
                }
            }
        }
    }

    static void ewmm(const Matrix& a, const Matrix& b, Matrix& target ) {
        if ( a.cols != b.cols || 
             a.rows  != b.rows  ) {
            throw std::runtime_error("Dimension mismatch in ewmm");
        }
        #pragma omp parallel for
        for(size_t i = 0; i < a.rows; i++ ) {
            for(size_t j = 0; j < a.cols; j++ ) {
                target(i, j) = a(i,j) * b(i,j);
            }
        }
    }

    static void gema(const Matrix& a, const Matrix& b, Matrix& target ) {
        if (a.cols != b.cols ) {
            throw std::runtime_error("Dimension mismatch in gema");
        }
        // schnelle variante für den standardfall
        if (b.rows == 1 ) {
            #pragma omp parallel for
            for(size_t i = 0; i < a.rows; i++ ) {
                for(size_t j = 0; j < b.cols; j++ ) {
                    target(i,j ) = a(i,j) + b(0,j);
                }
            }
        } else if(a.rows == b.rows ){
            #pragma omp parallel for
            for(size_t i = 0; i < a.rows; i++ ) {
                for(size_t j = 0; j < b.cols; j++ ) {
                    target(i,j ) = a(i,j) + b(i,j);
                }
            }
        } else {
            throw std::runtime_error("Dimension mismatch!");
        }
    };
};

#endif