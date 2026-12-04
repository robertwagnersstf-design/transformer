#ifndef CONST_H
#define CONST_H
#ifdef GRADCHECK
static const float  RELU_LEAKAGE         = 1.0f;
static const float  WORD_DROPOUT         = 0.f;
static const float  DROPOUT              = 0.f;
#else
static const float  RELU_LEAKAGE         = 0.01;
static const float  WORD_DROPOUT         = 0.05f;
static const float  DROPOUT              = 0.1f;
#endif
static const size_t EXPANSION_MULTIPLIER = 4;
static const float  ALPHA                = 3e-4;
static const float  ALPHA_MIN            = 3e-5;
static const int    LR_PATIENCE          = 4;    // Validierungen ohne Verbesserung bis Halbierung bzw. Abbruch
static const float  WEIGHT_DECAY         = 0.01f;
static const float  BETA1                = 0.9;
static const float  BETA2                = 0.999;
static const float  EPSILON              = 1e-7;
static const int    BATCHSIZE            = 64;
static const int    LOSS_CTR             = 3;
static const size_t MAX_LOSS_NO_IMPR     =500;
static const float  GRADIENT_THRESHOLD   = 1.f;
static const int    ALPHA_DECREASE_CTR   =100;
static const int    SAVE_FREQUENCY       =6400;
static const int    VAL_FREQUENCY        =5;   // Batches
static const size_t VAL_WINDOWS          =200;
static const int    OVERLAPP_OFFSET      =10;
static const int    LOSS_ACCUM           =15;
static const float  PERIOD               =1./500.;
static const float  AMPLITUDE            =ALPHA/2 ;
static const float  TEMPERATURE          =1.f/0.7;
static const float  REPETITION_PENALTY   =1.f/1.3;

enum EmbeddingType {
  ByCharacter = 0,
  ByWord      = 1
}; 

#endif