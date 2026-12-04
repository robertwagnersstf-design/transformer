#ifndef LM_HEAD_CPP
#define LM_HEAD_CPP
#include "lm_head.h"

LMHead::LMHead(Matrix& embeddings, size_t d_seq ): 
         embeddings  (embeddings                      ),
         d_embeddings(embeddings.rows, embeddings.cols),
         logits_cache(d_seq, embeddings.rows          ),
         d_logits    (d_seq, embeddings.rows          ),
         probs_cache (d_seq, embeddings.rows          ),
         max_idx     (d_seq                           ),
         d_transformer_output(d_seq, embeddings.cols  ),
         adam        (embeddings.rows, embeddings.cols) {};

Matrix& LMHead::forward(Matrix& transformer_output) {
    this -> embeddings.transpose();

    Matrix::gemm(transformer_output, this -> embeddings, this -> logits_cache);
    //this -> logits_cache *= TEMPERATURE;

    this -> logits_cache.ms_softmax(this -> probs_cache);

    this -> embeddings.transpose();

    return this -> probs_cache; 
};

Matrix& LMHead::forward_predict(Matrix& transformer_output, std::vector<size_t>& already_seen) {
    this -> embeddings.transpose();

    Matrix::gemm(transformer_output, this -> embeddings, this -> logits_cache);
    //this -> logits_cache *= TEMPERATURE;
    size_t predict_row = 0;
    for (size_t i = 0; i < already_seen.size(); ++i) {
        if (already_seen[i] != 1) predict_row = i;
        else break;
    }
    for(size_t i = 0; i < logits_cache.cols; i++) {
        logits_cache(predict_row, i) *= this -> inv_temperature;
    }
    int count = 0;
    int max_penalty_distance = 5;
    for (int i = (int)already_seen.size() - 1; i >= 0; i--) {
        size_t token_id = already_seen[i];

        if (token_id <= 1) continue; 

        float val = logits_cache(predict_row, token_id);
        
        if (val > 0) {
            logits_cache(predict_row, token_id) *= REPETITION_PENALTY;
        } else {
            logits_cache(predict_row, token_id) /= REPETITION_PENALTY; 
        }
        if (++count >= max_penalty_distance) break;
    }
    this -> logits_cache.ms_softmax(this -> probs_cache);

    this -> embeddings.transpose();

    return this -> probs_cache; 
};

Matrix& LMHead::backward(std::vector<size_t>&  target, Matrix& transformer_output) {
    this -> d_logits.zero_init();
    this -> d_embeddings.zero_init();

    this -> probs_cache.copy(this -> d_logits);

    d_logits.set_row(d_logits.rows - 1, 0.f);

    for(size_t i = 0; i < target.size() - 1; i++ ) {
        if(target[i + 1] == 1) {
            d_logits.set_row(i, 0.f);
            continue;
        }
        this -> d_logits(i, target[i + 1]) -= 1.f;
        //for(size_t j = 0; j < d_logits.cols; j++) {
        //    this -> d_logits(i, j) /= float(d_logits.rows);
        //}
    }
    this -> d_logits.transpose();
    Matrix::gemm(this -> d_logits, transformer_output, this -> d_embeddings );

    this -> d_logits.transpose();

    Matrix::gemm(this -> d_logits, this-> embeddings, this -> d_transformer_output );
    
    return this -> d_transformer_output;
};

void LMHead::learn() {
    this -> adam.learn(this ->embeddings );
};

void LMHead::step() {
    this -> adam.step( this -> d_embeddings);
};

float LMHead::squared_gradient_sum() {
    return this -> d_embeddings.squared_sum();
};
void LMHead::apply_scale(float f) {
    this -> d_embeddings *= f;
};

#endif