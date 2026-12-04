#ifndef DROPOUT_H
#define DROPOUT_H

#include <iostream>
#include <vector>
#include <string>
#include <unordered_map>
#include <sstream>
#include "../linear_algebra/matrix.h"
#include "../consts.h"
#include "adam.h"

class Dropout {
public:
    Matrix m;
    std::mt19937 gen;
    std::uniform_real_distribution<> dist;

    Dropout(size_t rows, size_t cols);
    void forward(Matrix& other);
    void backward(Matrix& other);
};

#endif