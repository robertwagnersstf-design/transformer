#ifndef CONST_H
#define CONST_H
static const float  RELU_LEAKAGE = 0.01;
static const size_t EXPANSION_MULTIPLIER = 4;
static const float ALPHA   = 1e-3;
static const float BETA1   = 0.9;
static const float BETA2   = 0.99;
static const float EPSILON = 1e-5;
static const int   BATCHSIZE = 50;
static const int   LOSS_CTR  = 3;
static const size_t MAX_LOSS_NO_IMPR=20000;
static const float GRADIENT_THRESHOLD = 1.f;
static const int  ALPHA_DECREASE_CTR=100;
static const int  SAVE_FREQUENCY=1000;
enum EmbeddingType {
  ByCharacter = 0,
  ByWord      = 1
}; 

#endif