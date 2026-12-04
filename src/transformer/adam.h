#ifndef ADAM_H
#define ADAM_H

#include <iostream>
#include <vector>
#include <string>
#include <unordered_map>
#include <sstream>
#include "../linear_algebra/matrix.h"
#include "../consts.h"
#include <math.h> 
#include <cmath>

class Adam {
public:
    Matrix d_w, m, v;
    int t = 1;
    float alpha = ALPHA;
    float min_alpha = .01*ALPHA;
    static inline float lr = ALPHA;

    Adam(size_t r, size_t c);
    Adam();
    void step(Matrix& d_w);
    void learn(Matrix& w);
};

#endif