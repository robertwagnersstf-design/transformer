#ifndef DROPOUT_CPP
#define DROPOUT_CPP
#include "dropout.h"

Dropout::Dropout(size_t rows, size_t cols ) : m   (rows, cols            ),
                                              gen (std::random_device{}()),
                                              dist(0.f, 1.f              ){};

void Dropout::forward(Matrix& other) {
    float inv = 1./(1. - DROPOUT);
    if(DROPOUT == 0.f ) {
        return;
    }
    for(size_t  i = 0; i < this -> m.rows; i++ ) {
        for(size_t j = 0; j < this -> m.cols; j++) {
            float p = this -> dist(this -> gen);
            if( p <= DROPOUT ) {
                this -> m(i,j) = 0.;
                other(i,j)     = 0.;
            } else {
                this -> m(i,j) = inv;
                other(i,j)    *= inv;
            }

        }
    }
};

void Dropout::backward(Matrix& other) {
    if(DROPOUT == 0.f ) {
        return;
    }
    Matrix::ewmm(this -> m, other, other);
};

#endif