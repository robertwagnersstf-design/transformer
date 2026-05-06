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

class Adam {
public:
    Matrix d_w, m, v;
    int t = 0;
    float alpha = ALPHA;
    
    Adam(size_t r, size_t c);
    void step();
    void step(Matrix& d_w);
    void step_local();
    void learn(Matrix& w);
    void store(Matrix& d_w);
};

#endif