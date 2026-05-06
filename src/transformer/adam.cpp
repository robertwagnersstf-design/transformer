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

void Adam::store(Matrix & d_w) {
    this -> d_w += d_w;
};

void Adam::step() {
    this -> d_w *= 1/BATCHSIZE;
    //this -> d_w.clip_gradients();
    this -> step_local();
    this -> d_w.zero_init();
}

void Adam::step(Matrix& d_w) {
    d_w.clip_gradients();

    for(size_t i = 0; i < this -> m.rows; i++ ) {
        for(size_t j = 0; j < this -> m.cols; j++ ) {
            this -> m(i,j) = BETA1*this -> m(i,j) + (1-BETA1) * d_w(i,j);
            this -> v(i,j) = BETA2*this -> v(i,j) + (1-BETA2) * d_w(i,j)*d_w(i,j);
        }
    }
};

void Adam::step_local() {
    for(size_t i = 0; i < this -> m.rows; i++ ) {
        for(size_t j = 0; j < this -> m.cols; j++ ) {
            this -> m(i,j) = BETA1*this -> m(i,j) + (1-BETA1) * this -> d_w(i,j);
            this -> v(i,j) = BETA2*this -> v(i,j) + (1-BETA2) * this -> d_w(i,j)*this -> d_w(i,j);
        }
    }
}

void Adam::learn(Matrix& w) {
    
    float bc1 = 1.0f / (1.0f - pow(BETA1, this -> t));
    float bc2 = 1.0f / (1.0f - pow(BETA2, this -> t));
    
    for(size_t i = 0; i < this -> m.rows; i++ ) {
        for(size_t j = 0; j < this -> m.cols; j++ ) {
            float m = this -> m(i, j) * bc1 ;
            float v = this -> v(i, j) * bc2;
            float weight_decay = 0.0001f;
            w(i,j) -= weight_decay * w(i,j);
            //std::cout << "W: " << w(i,j) <<", delta: " << (m/(sqrt(v)+EPSILON) * ALPHA) <<"\n";
            w(i,j) -= m/(sqrt(v)+EPSILON) * ALPHA;
        }
    }
    this -> t++;
    if(t%ALPHA_DECREASE_CTR == 0 ) this -> alpha *= .95;
}
#endif