#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <iostream>
#include <vector>
#include <unordered_set>
#include <unordered_map>
#include <string>
#include <sstream>
#include "../linear_algebra/matrix.h"
#include "../consts.h"
#include "../transformer/adam.h"
#include <regex>
#include <algorithm>
#include "../transformer/dropout.h"
#define dict_type std::unordered_map<std::string, int>

class Tokenizer {
public:
    
    Tokenizer(std::vector<std::string> dictionary_list, size_t d_model, size_t d_seq, EmbeddingType type = EmbeddingType::ByWord);

    Matrix embeddings, d_embeddings;
    Matrix postional_encoding;
    Matrix current_input;

    Dropout drop_embedd;

    std::vector<size_t> current_sequence;
    std::vector<size_t> current_input_ids;
    std::vector<std::vector<uint8_t>> loss_mask;   // je Sequenz: zaehlt dieses Ziel im Loss? leer -> alle
    void build_loss_mask(const std::string& role, const std::string& boundary_prefix);
    std::mt19937 rng{std::random_device{}()};

    std::vector<Matrix> input_token, input_token_pe;
    
    Adam adam;
    size_t dict_size, d_model, d_seq;
    dict_type dictionary;

    std::vector<std::string> words;
    std::vector<std::vector<size_t>> sequence;
    std::vector<std::pair<size_t,size_t>> valid_subsequences;

    std::vector<float> padding_start_index;
    EmbeddingType embeddingtype;

    Matrix& text_to_input(const std::string& text );

    Matrix& text_to_input(size_t seq_start, size_t seq_end, float unk_rate = 0.f, const std::string& keep_prefix = "", size_t seq_idx = 0, bool apply_dropout = true);
    
    void backwards(Matrix & gradient, size_t seq_idx);
    void backwards(Matrix & gradient );
    void learn();
    void step();

    float squared_gradient_sum();
    void apply_scale(float f);

    std::vector<std::string> generate_chunks_from_text(std:: string& text );
    std::vector<std::string> generate_chunks_from_text_by_c(std:: string& text );

    void feed_full_text(std::string text );

    void store_as_one_sequence(std::string& text );

    static std::string prepare_tokensplit(std::string& text );

    // BPE: Merge-Regeln (Paar -> Rang) und Zerlegung bereits normalisierten Texts
    std::unordered_map<std::string, size_t> bpe_ranks;
    bool load_bpe(const std::string& path);
    std::string bpe_encode(const std::string& clean_text) const;

    void pop_last();
    void print_subsequence(size_t idx);
    static void create_chunks(std::vector<std::string>& tokens, std::vector<std::string>& chunks, size_t d_seq) {
        std::stringstream chunk;

        size_t stride = d_seq - OVERLAPP_OFFSET;
        size_t end = d_seq;
        while(end > 3 ) {
            for (size_t start = 0; start + end <= tokens.size(); start += stride) {
                std::stringstream chunk;

                for (size_t j = 0; j < d_seq; ++j) {
                    chunk << tokens[start + j] << " ";
                    if(tokens[start + j ] == "#" ) {
                        start = start + j - stride + 1;
                        break;
                    }
                }
                chunks.push_back(chunk.str());
            }
            --end;
        }
    }

    static void get_token(std::vector<std::string> & target, std::string & text) {
        std::cout << "\nPreparing Tokens from text\n";
        std::string stripped = Tokenizer::prepare_tokensplit(text);

        std::unordered_set<std::string> seen;
        size_t total = 0;
        for(size_t start = 0; start < stripped.size(); ) {
            size_t end = stripped.find(' ', start);
            if(end == std::string::npos) end = stripped.size();
            if(end > start) {
                seen.emplace(stripped, start, end - start);
                ++total;
            }
            start = end + 1;
        }
        std::vector<std::string> all_token(seen.begin(), seen.end());
        Tokenizer::unique(all_token, target);

        std::cout << "\nDone, " << total << " Token, " << target.size() << " verschiedene\n";
    }
    static void unique(std::vector<std::string>& token, std::vector<std::string> & words) {
        std::sort(token.begin(), token.end());
        auto last = std::unique(token.begin(), token.end());
        token.erase(last, token.end());

        size_t curr_idx = 3;

        for(auto word: token) {
            if (word == "#" || word == "*" || word == "^" || word == "") {
                continue;
            }

            std::pair<std::string,size_t> entry(word, curr_idx);
            words.push_back(word);
            ++curr_idx;
        }
    }

    static void split(const std::string& text, std::vector<std::string>& target, const std::string delimiter ) {
        if (delimiter.empty()) {
            for (char c : text) {
                target.push_back(std::string(1,c));
            }
        } else {
            size_t start = 0;
            size_t end   = text.find(delimiter);
            std::string token = text.substr(start, end-start);
            while( end != std::string::npos ) {
                if( end - start > 0 ) {
                    target.push_back(text.substr(start, end-start) );
                }

                start = end + delimiter.length();
                end   = text.find(delimiter, start);
            }

            if( start < text.length() ) {
                target.push_back(text.substr(start) );
            }
        }
    }
};


#endif