#ifndef TRANSFORMER_H
#define TRANSFORMER_H

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <unordered_map>
#include <sstream>
#include "../linear_algebra/matrix.h"
#include "transformer_block.h"
#include "../token/tokenizer.h"
#include "../consts.h"
#include "lm_head.h"

class Transformer {
public:
    Transformer(size_t d_seq, size_t d_model, size_t d_heads, size_t repetitions, std::vector<std::string> dictionary_list, EmbeddingType type = EmbeddingType::ByWord,std::string save_path = "");

    size_t d_seq, d_model, d_heads, repetitions;
    size_t run_count = 0;

    Tokenizer tokenizer;
    std::vector<TransformerBlock> model;
    LMHead lm_head;

    std::string save_path;

    float current_loss = 0.f;
    
    void feed(std::string text);
    void run(size_t input_index);
    void backprop(size_t run_index);
    
    void learn();
    void step();

    void training_loop(const std::vector<std::string>& data);

    size_t predict(Matrix& res, size_t row_idx = -1);
    size_t predict_k(Matrix& res, size_t k );

    std::string word_from_index(size_t index);

    float calc_loss(std::vector<size_t>&  target);
    void test_result(Matrix& r);
    std::string predict_word(std::string text);

    void global_norm_clipping();
    std::string generate_text(std::string query);
    void save_model(const std::string& filename);

    static Transformer load_model(const std::string& filename) {
        std::ifstream in_meta(filename +".meta");
        if (!in_meta.is_open()) throw std::runtime_error("Konnte Meta-Datei nicht öffnen: " + filename);

        // 1. Header lesen
        int d_s, d_h, d_m,d_r,d_t;
        std::string line;
        if (std::getline(in_meta, line)) {
            std::sscanf(line.c_str(), "%d,%d,%d,%d,%d", &d_s, &d_h, &d_m, &d_r, &d_t);
        }
        EmbeddingType t = d_t == 0 ? EmbeddingType::ByCharacter : EmbeddingType::ByWord;
        // 2. Vokabular-Liste sammeln
        std::vector<std::string> vocab;
        int len;
        std::cout<< d_s << "," << d_h <<"\n";
        while (in_meta >> len) {
            in_meta.get(); // Das Leerzeichen fressen
            std::string token(len, ' ');
            in_meta.read(&token[0], len);
            vocab.push_back(token);
        }
        in_meta.close();

        // 3. Den Transformer mit der Liste initialisieren
        // Hier wird dein normaler Konstruktor aufgerufen
        Transformer model(d_s, d_m, d_h, d_r, vocab, t, filename);

        std::ifstream in_model(filename + ".model", std::ios::binary);
            if (!in_model.is_open()) throw std::runtime_error("Weights Datei nicht gefunden!");

        model.tokenizer.embeddings.load(in_model);
        model.tokenizer.adam.m.load(in_model);
        model.tokenizer.adam.v.load(in_model);

        for(auto m: model.model) {
            m.ln_attention.beta.load(in_model);
            m.ln_attention.gamma.load(in_model);
            m.ln_attention.adam_beta.m.load(in_model);
            m.ln_attention.adam_beta.v.load(in_model);
            m.ln_attention.adam_gamma.m.load(in_model);
            m.ln_attention.adam_gamma.v.load(in_model);

            m.mha.w0.load(in_model);
            m.mha.b_w0.load(in_model);
            m.mha.adam_w0.m.load(in_model);
            m.mha.adam_w0.v.load(in_model);
            m.mha.adam_bw0.m.load(in_model);
            m.mha.adam_bw0.v.load(in_model);

            m.mha.w_k.load(in_model);
            m.mha.b_k.load(in_model);
            m.mha.adam_k.m.load(in_model);
            m.mha.adam_k.v.load(in_model);
            m.mha.adam_bk.m.load(in_model);
            m.mha.adam_bk.v.load(in_model);
            
            m.mha.w_q.load(in_model);
            m.mha.b_q.load(in_model);
            m.mha.adam_q.m.load(in_model);
            m.mha.adam_q.v.load(in_model);
            m.mha.adam_bq.m.load(in_model);
            m.mha.adam_bq.v.load(in_model);

            m.mha.w_v.load(in_model);
            m.mha.b_v.load(in_model);
            m.mha.adam_v.m.load(in_model);
            m.mha.adam_v.v.load(in_model);
            m.mha.adam_bv.m.load(in_model);
            m.mha.adam_bv.v.load(in_model);

            m.expansion.w.load(in_model);
            m.expansion.adam.m.load(in_model);
            m.expansion.adam.v.load(in_model);
            m.expansion.bias.load(in_model);
            m.expansion.adam_b.m.load(in_model);
            m.expansion.adam_b.v.load(in_model);

            m.final.w.load(in_model);
            m.final.adam.m.load(in_model);
            m.final.adam.v.load(in_model);
            m.final.bias.load(in_model);
            m.final.adam_b.m.load(in_model);
            m.final.adam_b.v.load(in_model);

            m.ln_ffn.beta.load(in_model);
            m.ln_ffn.gamma.load(in_model);
            m.ln_ffn.adam_beta.m.load(in_model);
            m.ln_ffn.adam_beta.v.load(in_model);
            m.ln_ffn.adam_gamma.m.load(in_model);
            m.ln_ffn.adam_gamma.v.load(in_model);
        }
        return model;
    }
};

#endif