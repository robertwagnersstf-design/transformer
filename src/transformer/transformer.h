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
#include <csignal>
#include <atomic>

extern std::atomic<bool> keep_running;

class Transformer {
public:
    Transformer(size_t d_seq, size_t d_model, size_t d_heads, size_t repetitions, std::vector<std::string> dictionary_list, EmbeddingType type = EmbeddingType::ByWord,std::string save_path = "");
    
    std::string save_path;
    size_t d_seq, d_model, d_heads, repetitions;
    size_t run_count = 0;
    size_t top_k = 1;
    float top_p = 0.f;      // > 0: Nucleus-Sampling, top_k ist dann die Obergrenze
    size_t best_of = 1;     // Chat: so viele Antworten sampeln, plausibelste nehmen
    size_t no_repeat = 3;   // Wortgruppen dieser Laenge aus frueheren Antworten nicht wiederholen, 0 = aus
    std::string speaker = "<mephisto>";   // dessen fruehere Repliken zaehlen fuer die Sperre
    std::vector<size_t> banned_next;      // fuer den naechsten Schritt gesperrte Tokens
    double gen_logprob = 0.;
    size_t gen_tokens = 0;
    std::string boundary_prefix = "#";
    std::string test_prompt = "wer weiß";
    std::vector<std::string> test_prompts;
    std::string neutral_prompt = "<faust> <mephisto>";   // Kontext ohne Frage fuer MMI   // Proben bei jeder Validierung; leer -> test_prompt
    void print_samples();
    float best_val = 1e7f;
    size_t last_loss_count = 0;   // Zahl der Ziele, die im letzten calc_loss gezaehlt haben

    Tokenizer tokenizer;
    std::vector<TransformerBlock> model;
    LMHead lm_head;

    float current_loss = 0.f;
    
    void feed(std::string text);
    void run(size_t input_index);
    void run( size_t start, size_t len, size_t seq_idx = 0, float unk_rate = WORD_DROPOUT );
    float validation_loss();
    void run_eval( size_t start, size_t len, size_t seq_idx );
    void run_generate( size_t input_index );
    void run_generate( size_t start, size_t len );
    void backprop(size_t run_index);
    void backprop( size_t start, size_t len);
    
    void learn();
    void step();

    void training_loop();
    void training_loop_shuffle();

    size_t predict(Matrix& res, size_t row_idx = -1);
    size_t predict_k(Matrix& res, size_t row_idx, size_t k, float p = 0.f );

    std::string word_from_index(size_t index);

    float calc_loss(std::vector<size_t>&  target);
    void test_result(Matrix& r);

    std::string predict_word(std::string text, size_t row );

    void global_norm_clipping();
    std::string generate_text(std::string query, size_t max_tokens = 0);
    std::string generate_best(const std::string& query, size_t n, size_t max_tokens = 0);
    std::string generate_mmi(const std::string& query, const std::string& neutral, size_t n,
                             size_t max_tokens = 0, float lambda = 0.5f);
    double answer_logprob(const std::string& context, const std::string& answer);

    void save_model(const std::string& filename);
    void generate_chunks_from_text(std::string& text);

    void chat(const std::string& user_role = "", const std::string& bot_role = "");
    std::string chat_mode = "";   // gierig, sample, best, mmi; leer -> best bei best_of > 1, sonst sample
    std::string respond(const std::string& mode, size_t n, const std::string& history, const std::string& neutral);
    bool is_boundary(const std::string& word);

    static void signal_handler(int signal) {
        if (signal == SIGINT) {
            std::cout << "\n[!] Abbruchsignal empfangen. Beende aktuellen Batch und speichere..." << std::endl;
            keep_running = false;
        }
    }
    static Transformer load_model(const std::string& filename, bool with_adam = true) {
        std::cout << "\nLoading Model from " << filename << "\n";
        std::ifstream in_meta(filename +".meta");
        if (!in_meta.is_open()) throw std::runtime_error("Konnte Meta-Datei nicht öffnen: " + filename);

        // 1. Header lesen
        int d_s, d_h, d_m,d_r,d_t,d_a;
        char prefix[16] = "#";
        std::string line;
        if (std::getline(in_meta, line)) {
            std::sscanf(line.c_str(), "%d,%d,%d,%d,%d,%d,%15s", &d_s, &d_h, &d_m, &d_r, &d_t,&d_a, prefix);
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
       model.boundary_prefix = prefix;

        std::ifstream in_model(filename + ".model", std::ios::binary);
        if (!in_model.is_open()) throw std::runtime_error("Weights Datei nicht gefunden!");

        // Hilfsfunktion: Überspringt genau ein Adam-Paar (m und v)
        auto skip_adam = [&](std::ifstream& in) {
            for (int i = 0; i < 2; ++i) {
                size_t r, c;
                in.read(reinterpret_cast<char*>(&r), sizeof(size_t));
                in.read(reinterpret_cast<char*>(&c), sizeof(size_t));
                in.seekg(r * c * sizeof(float), std::ios::cur);
            }
        };

        // --- Tokenizer ---
        model.tokenizer.embeddings.load(in_model);
        if (with_adam) {
            model.tokenizer.adam.m.load(in_model);
            model.tokenizer.adam.v.load(in_model);
            model.tokenizer.adam.t = d_a;
        } else {
            skip_adam(in_model);
        }

        for(auto& m: model.model) {
            // --- LayerNorm Attention ---
            m.ln_attention.beta.load(in_model);
            m.ln_attention.gamma.load(in_model);
            if (with_adam) {
                m.ln_attention.adam_beta.m.load(in_model);  m.ln_attention.adam_beta.v.load(in_model);  m.ln_attention.adam_beta.t = d_a;
                m.ln_attention.adam_gamma.m.load(in_model); m.ln_attention.adam_gamma.v.load(in_model); m.ln_attention.adam_gamma.t = d_a;
            } else {
                skip_adam(in_model); skip_adam(in_model);
            }

            // --- MHA W0 & BW0 ---
            m.mha.w0.load(in_model);
            m.mha.b_w0.load(in_model);
            if (with_adam) {
                m.mha.adam_w0.m.load(in_model);   m.mha.adam_w0.v.load(in_model);   m.mha.adam_w0.t = d_a;
                m.mha.adam_bw0.m.load(in_model);  m.mha.adam_bw0.v.load(in_model);  m.mha.adam_bw0.t = d_a;
            } else {
                skip_adam(in_model); skip_adam(in_model);
            }

            // --- MHA WK & BK ---
            m.mha.w_k.load(in_model);
            m.mha.b_k.load(in_model);
            if (with_adam) {
                m.mha.adam_k.m.load(in_model);    m.mha.adam_k.v.load(in_model);    m.mha.adam_k.t = d_a;
                m.mha.adam_bk.m.load(in_model);   m.mha.adam_bk.v.load(in_model);   m.mha.adam_bk.t = d_a;
            } else {
                skip_adam(in_model); skip_adam(in_model);
            }

            // --- MHA WQ & BQ ---
            m.mha.w_q.load(in_model);
            m.mha.b_q.load(in_model);
            if (with_adam) {
                m.mha.adam_q.m.load(in_model);    m.mha.adam_q.v.load(in_model);    m.mha.adam_q.t = d_a;
                m.mha.adam_bq.m.load(in_model);   m.mha.adam_bq.v.load(in_model);   m.mha.adam_bq.t = d_a;
            } else {
                skip_adam(in_model); skip_adam(in_model);
            }

            // --- MHA WV & BV ---
            m.mha.w_v.load(in_model);
            m.mha.b_v.load(in_model);
            if (with_adam) {
                m.mha.adam_v.m.load(in_model);    m.mha.adam_v.v.load(in_model);    m.mha.adam_v.t = d_a;
                m.mha.adam_bv.m.load(in_model);   m.mha.adam_bv.v.load(in_model);   m.mha.adam_bv.t = d_a;
            } else {
                skip_adam(in_model); skip_adam(in_model);
            }

            // --- Expansion ---
            m.expansion.w.load(in_model);
            if (with_adam) {
                m.expansion.adam.m.load(in_model); m.expansion.adam.v.load(in_model); m.expansion.adam.t = d_a;
            } else { skip_adam(in_model); }
            m.expansion.bias.load(in_model);
            if (with_adam) {
                m.expansion.adam_b.m.load(in_model); m.expansion.adam_b.v.load(in_model); m.expansion.adam_b.t = d_a;
            } else { skip_adam(in_model); }

            // --- Final ---
            m.final.w.load(in_model);
            if (with_adam) {
                m.final.adam.m.load(in_model); m.final.adam.v.load(in_model); m.final.adam.t = d_a;
            } else { skip_adam(in_model); }
            m.final.bias.load(in_model);
            if (with_adam) {
                m.final.adam_b.m.load(in_model); m.final.adam_b.v.load(in_model); m.final.adam_b.t = d_a;
            } else { skip_adam(in_model); }

            // --- LayerNorm FFN ---
            m.ln_ffn.beta.load(in_model);
            m.ln_ffn.gamma.load(in_model);
            if (with_adam) {
                m.ln_ffn.adam_beta.m.load(in_model);  m.ln_ffn.adam_beta.v.load(in_model);  m.ln_ffn.adam_beta.t = d_a;
                m.ln_ffn.adam_gamma.m.load(in_model); m.ln_ffn.adam_gamma.v.load(in_model); m.ln_ffn.adam_gamma.t = d_a;
            } else {
                skip_adam(in_model); skip_adam(in_model);
            }
        }
        std::cout << "\nModel loaded\n";
        std::ifstream in_state(filename + ".state");
        if (in_state >> model.best_val >> Adam::lr) {
            std::cout << "Trainingsstand: bester Validation Loss " << model.best_val << ", Lernrate " << Adam::lr << "\n";
        }
        return model;
    }
};

#endif