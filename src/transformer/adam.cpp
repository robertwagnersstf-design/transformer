#include "adam.h"

#ifndef ADAM_CPP
#define ADAM_CPP


Adam::Adam(size_t r, size_t c):
    m  (r,c),
    v  (r,c),
    d_w(r,c)  {
        this -> m.zero_init();
        this -> v.zero_init();
        this -> d_w.zero_init();
        this -> t = 1;
    };
Adam::Adam() {};

void Adam::step(Matrix& d_w) {
    this -> d_w += d_w;
};

void Adam::learn(Matrix& w) {
    this -> d_w *= 1 / float(BATCHSIZE);
    this -> d_w.clip_gradients();

    float bc1 = 1.0f / (1.0f - pow(BETA1, this -> t));
    float bc2 = 1.0f / (1.0f - pow(BETA2, this -> t));
    float decay = this -> m.rows > 1 ? WEIGHT_DECAY : 0.f;
    
    for(size_t i = 0; i < this -> m.rows; i++ ) {
        for(size_t j = 0; j < this -> m.cols; j++ ) {
            float grad = this -> d_w(i,j);
            if(std::isnan(grad) ) {
                std::stringstream ss;
                ss << "Nan in Adam detected, rows: " << this -> d_w.rows << ", cols " << this -> d_w.cols <<
                                             "m: "   << this -> m(i,j)    << ", v: "   << this -> v(i,j);
                throw std::runtime_error(ss.str()); 
            }
            this -> m(i,j) = BETA1*this -> m(i,j) + (1-BETA1) * grad;
            this -> v(i,j) = BETA2*this -> v(i,j) + (1-BETA2) * grad*grad;

            float m = this -> m(i, j) * bc1 ;
            float v = this -> v(i, j) * bc2;
            w(i,j) -= Adam::lr * ( m/(sqrt(v)+EPSILON) + decay * w(i,j) );
        }
    }
    this -> t++;
    this -> alpha = this -> alpha > this -> min_alpha ? this -> alpha * .995f : this -> alpha;
    this -> d_w.zero_init();
}
#endif