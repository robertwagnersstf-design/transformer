#include "tokenizer.h"

#ifndef TOKENIZER_CPP
#define TOKENIZER_CPP


Tokenizer::Tokenizer(std::vector<std::string> dictionary_list, size_t d_model, size_t d_seq, EmbeddingType type ) : 
                embeddings        (dictionary_list.size() + 3 , d_model, false),
                d_embeddings      (dictionary_list.size() + 3 , d_model, false),
                d_model           (d_model                                    ),
                dict_size         (dictionary_list.size()                     ),
                dictionary        (                                           ),
                d_seq             (d_seq                                      ),
                input_token_pe    (                                           ),
                input_token       (                                           ),
                current_input     (d_seq, d_model                             ),
                postional_encoding(d_seq, d_model                             ),
                embeddingtype     (type                                       ),
                sequence          (                                           ),
                words             (                                           ),
                adam              (dictionary_list.size() + 3,d_model         ),
                padding_start_index(                                          ),
                drop_embedd       (d_seq,d_model                              ){
    size_t curr_idx = 3;
    this -> dictionary.insert(std::pair<std::string,size_t>("*", 0));
    this -> dictionary.insert(std::pair<std::string,size_t>("^", 1));
    this -> dictionary.insert(std::pair<std::string,size_t>("#", 2));
    words = {"*", "^", "#"};

    if(dictionary_list.size() > 0 ) {
                        
        for(auto word: dictionary_list) {
            std::pair<std::string,size_t> entry(word, curr_idx);
            this -> dictionary.insert(entry);
            words.push_back(word);
            ++curr_idx;
        }
        this -> embeddings.embedding_init();
        this -> postional_encoding.positional_encoding_init();

        this -> d_embeddings.zero_init();
    }
    this -> current_sequence.resize(this -> d_seq, 0);
    this -> current_input_ids.resize(this -> d_seq, 0);
};

Matrix& Tokenizer::text_to_input(const std::string& text ) {
    std::vector<std::string> tokens;
    std::string to_split = text;
    std::vector<size_t> new_sequence;

    Tokenizer::split(to_split, tokens, this -> embeddingtype == EmbeddingType::ByCharacter ? "" : " ");

    Matrix new_input(d_seq, d_model);
    Matrix new_pe(d_seq, d_model);

    size_t first = tokens.size() > this -> d_seq ? tokens.size() - this -> d_seq : 0;
    size_t current_row = 0;
    for(size_t i = first; i < tokens.size(); i++ ) {
        std::string token = tokens[i];

        auto it = this -> dictionary.find(token);
        size_t token_index = 0;
        if (it != this -> dictionary.end() ) {
            token_index = it -> second;
        }
        for(size_t j = 0; j < this -> d_model; j++ ) {
            new_input(current_row, j ) = this -> embeddings(token_index, j);
        } 
        new_sequence.push_back(token_index);
        ++current_row;
    }
    if(current_row < this -> d_seq ) {
        this -> padding_start_index.push_back(current_row);
        for(size_t i = current_row; i < this -> d_seq ; i++ ) {
            for(size_t j = 0; j < this -> d_model; j++ ) {
                new_input(i, j ) = this -> embeddings(1, j); //Padding
            }
            new_sequence.push_back(1);
        }
    }
    new_input *= sqrt(float(this -> d_model) );

    this -> input_token.push_back(new_input);
    this -> sequence.push_back(new_sequence);
    
    Matrix::gema(new_input, this -> postional_encoding, new_pe);
    
    this -> input_token_pe.push_back(new_pe);
   
    return this -> input_token_pe.back();
};

// unk_rate: Anteil der Eingabe-Tokens, die durch Unbekannt (0) ersetzt werden; Ziele bleiben echt
Matrix& Tokenizer::text_to_input(size_t seq_start, size_t seq_len, float unk_rate, const std::string& keep_prefix, size_t seq_idx, bool apply_dropout ) {
    std::uniform_real_distribution<float> coin(0.f, 1.f);

    size_t idx = 0;
    for(size_t i = seq_start; i < seq_start + seq_len; i++ ) {
        size_t target_index = this -> sequence[seq_idx][i];
        current_sequence[i-seq_start] = target_index;

        size_t token_index = target_index;
        bool keep = target_index <= 2 || (!keep_prefix.empty() && this -> words[target_index].rfind(keep_prefix, 0) == 0);
        if(!keep && unk_rate > 0.f && coin(this -> rng) < unk_rate) token_index = 0;
        current_input_ids[i-seq_start] = token_index;
        if(seq_idx < this -> loss_mask.size() && !this -> loss_mask[seq_idx].empty() && !this -> loss_mask[seq_idx][i]) {
            current_sequence[i-seq_start] = 1;   // wie Padding: zaehlt nicht im Loss
        }

        for(size_t j = 0; j < this -> d_model; j++ ) {
            current_input(i - seq_start, j ) = this -> embeddings(token_index, j);
        } ;
        ++idx;
    }
    if( idx < this -> d_seq ) {
        for(size_t i = idx ; i < this -> d_seq ; i++ ) {
            current_sequence[i] = 1;
            current_input_ids[i] = 1;
            for(size_t j = 0; j < this -> d_model; j++ ) {
                current_input(i, j ) = this -> embeddings(1, j); //Padding;
            }
        }
    }
    current_input *= sqrt(float(this -> d_model) );
    
    current_input += this -> postional_encoding;
    if(apply_dropout) this -> drop_embedd.forward(current_input);
    
    return current_input;
};

void Tokenizer::backwards(Matrix & gradient, size_t seq_idx) {
    this -> d_embeddings.zero_init();
    for(size_t i = 0; i < this -> sequence[seq_idx].size(); i++ ) {
        size_t token_index = this -> sequence[seq_idx][i];
        for(size_t j = 0; j < this -> d_model; j++ ) {
            this -> d_embeddings(token_index,j) += gradient(i,j);
        }
    }
    
};

void Tokenizer::backwards(Matrix & gradient) {
    this -> drop_embedd.backward(gradient);

    this -> d_embeddings.zero_init();
    for(size_t i = 0; i < this -> d_seq; i++ ) {
        size_t token_index = this -> current_input_ids[i];
        for(size_t j = 0; j < this -> d_model; j++ ) {
            this -> d_embeddings(token_index,j) += gradient(i,j);
        }
    }  
};

void Tokenizer::learn() {
    this -> adam.learn(this -> embeddings );
};
void Tokenizer::step() {
    this -> adam.step(this -> d_embeddings);
};

float Tokenizer::squared_gradient_sum() {
    return this -> d_embeddings.squared_sum();
};
void Tokenizer::apply_scale(float f) {
    this -> d_embeddings *= f;
};

void Tokenizer::pop_last() {
    this -> sequence.pop_back();
    this -> input_token.pop_back();
    this -> input_token_pe.pop_back();
}

void Tokenizer::feed_full_text(std::string text ) {
    std::cout << "\nConverting Text Chunks\n";
    std::vector<std::string> chunks = this -> generate_chunks_from_text(text );
    for(auto chunk: chunks) {
        //std::cout << chunk << "\n";
        this -> text_to_input(chunk);
    }
    std::cout << "\nCreated "<< chunks.size() << " Chunks\n";
}
void Tokenizer::store_as_one_sequence(std::string& text ) {
    std::cout << "\nConverting Text to Sequence\n";
    std::string clean_text = Tokenizer::prepare_tokensplit(text);

    std::vector<size_t> proper_starts;
    proper_starts.push_back(0);

    Matrix dummy(0,0);
    std::vector<size_t> big_sequence;
    big_sequence.reserve(clean_text.size() / 4);
    std::string token;
    for(size_t start = 0; start < clean_text.size(); ) {
        size_t end = clean_text.find(' ', start);
        if(end == std::string::npos) end = clean_text.size();
        if(end > start) {
            token.assign(clean_text, start, end - start);
            auto it = this -> dictionary.find(token);
            big_sequence.push_back(it != this -> dictionary.end() ? it -> second : 0);
            if(token == "." && proper_starts.size() < 64) {
                proper_starts.push_back(big_sequence.size());
            }
        }
        start = end + 1;
    }
    this -> sequence.push_back(big_sequence);
    this -> input_token.push_back(dummy);
    this -> input_token_pe.push_back(dummy);

    this -> valid_subsequences.clear();
    for(size_t i = 0; i + 1 < proper_starts.size(); i++ ) {
        for(size_t j = i + 1; j < proper_starts.size(); j++ ) {
            if(proper_starts[j] - proper_starts[i] > this -> d_seq ) break;
            this -> valid_subsequences.push_back(std::pair(proper_starts[i],proper_starts[j] - 1));
        }
    }
    std::cout << "\nSequence of size "<<  big_sequence.size() <<" created\n";
    std::cout << "Printing Subsequence samples\n";

    for(size_t i = 0; i < 10 && i < this -> valid_subsequences.size(); i++ ) {
        this -> print_subsequence(i);
    }
}

void Tokenizer::print_subsequence(size_t idx) {
    std::pair seq = this -> valid_subsequences[idx];
    for(size_t i = seq.first; i <= seq.second; i++ ) {
        std::cout << this -> words[this -> sequence[0][i]] << " " ;
    }
    std::cout << "\n";
}

std::vector<std::string> Tokenizer::generate_chunks_from_text(std:: string& text ) {
    std::string clean_text = this -> prepare_tokensplit(text);
    std::vector<std::string> all_tokens;
    std::vector<std::string> all_chunks;
    
    Tokenizer::split(clean_text, all_tokens, " ");
  
    Tokenizer::create_chunks(all_tokens, all_chunks, this -> d_seq );

    return all_chunks;
};

std::vector<std::string> Tokenizer::generate_chunks_from_text_by_c(std:: string & text ) {
     std::transform(text.begin(), text.end(), text.begin(),
        [](unsigned char c){ return std::tolower(c); });

    std::vector<std::string> all_tokens;
    std::vector<std::string> all_chunks;

    std::stringstream result;
    std::vector<std::string> part_texts;

    for (char c : text) {
        if (c == '\n'  || c == '\t') {
            result << " ";
        } else if ( c == '\r') {
            result << "";
        } else {
            result << c;
        } 
    }
    Tokenizer::split(result.str(), all_tokens, "");

    Tokenizer::create_chunks(all_tokens, all_chunks, this -> d_seq );

    return all_chunks;
}

std::string Tokenizer::prepare_tokensplit(std::string & text) {
    for(auto [upper, lower]: {std::pair{"Ä", "ä"}, {"Ö", "ö"}, {"Ü", "ü"}}) {
        for(size_t pos = text.find(upper); pos != std::string::npos; pos = text.find(upper, pos)) {
            text.replace(pos, 2, lower);
        }
    }
    std::transform(text.begin(), text.end(), text.begin(),
        [](unsigned char c){ return std::tolower(c); });

    const std::string punct = ".,!?;:-()\"";
    std::string result;
    result.reserve(text.size() + text.size() / 4);
    auto space = [&result]() { if(!result.empty() && result.back() != ' ') result += ' '; };

    for (char c : text) {
        if (punct.find(c) != std::string::npos) {
            space();
            result += c;
            result += ' ';
        } else if (c == ' ' || c == '\n' || c == '\t' || c == '\r') {
            space();
        } else {
            result += c;
        }
    }
    if(!result.empty() && result.back() == ' ') result.pop_back();
    return result;
}

bool Tokenizer::load_bpe(const std::string& path) {
    std::ifstream in(path);
    if(!in.is_open()) return false;
    std::string line;
    size_t rank = 0;
    while(std::getline(in, line)) {
        if(!line.empty() && line.back() == '\r') line.pop_back();
        if(line.find(' ') == std::string::npos) continue;
        this -> bpe_ranks.emplace(line, rank++);
    }
    std::cout << "BPE: " << rank << " Merges geladen\n";
    return true;
}

// Wie tools/bpe.py: Zeichen (UTF-8) mit </w> am Wortende, dann wiederholt das Paar mit kleinstem Rang verschmelzen
std::string Tokenizer::bpe_encode(const std::string& clean_text) const {
    if(this -> bpe_ranks.empty()) return clean_text;
    const std::string punct = ".,!?;:-()\"";
    std::string out;
    std::vector<std::string> words;
    Tokenizer::split(clean_text, words, " ");

    for(auto& w: words) {
        if(!out.empty()) out += ' ';
        if(w[0] == '<' || (w.size() == 1 && punct.find(w[0]) != std::string::npos)) {
            out += w;
            continue;
        }
        std::vector<std::string> syms;
        for(size_t i = 0; i < w.size(); ) {
            unsigned char c = w[i];
            size_t len = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : 4;
            syms.push_back(w.substr(i, len));
            i += len;
        }
        syms.back() += "</w>";

        while(syms.size() > 1) {
            size_t best_rank = SIZE_MAX, best = 0;
            for(size_t i = 0; i + 1 < syms.size(); i++ ) {
                auto it = this -> bpe_ranks.find(syms[i] + " " + syms[i + 1]);
                if(it != this -> bpe_ranks.end() && it -> second < best_rank) {
                    best_rank = it -> second;
                    best = i;
                }
            }
            if(best_rank == SIZE_MAX) break;
            const std::string a = syms[best], b = syms[best + 1];
            std::vector<std::string> merged;
            for(size_t i = 0; i < syms.size(); ) {
                if(i + 1 < syms.size() && syms[i] == a && syms[i + 1] == b) {
                    merged.push_back(a + b);
                    i += 2;
                } else {
                    merged.push_back(syms[i++]);
                }
            }
            syms = merged;
        }
        for(size_t i = 0; i < syms.size(); i++ ) {
            if(i > 0) out += ' ';
            const std::string& s = syms[i];
            if(s.size() >= 4 && s.compare(s.size() - 4, 4, "</w>") == 0) out += s.substr(0, s.size() - 4);
            else out += s + "@@";
        }
    }
    return out;
}

#endif
// Ziele zaehlen nur innerhalb von Repliken der Rolle, inklusive des Rollen-Tokens, das die Replik beendet
void Tokenizer::build_loss_mask(const std::string& role, const std::string& boundary_prefix) {
    this -> loss_mask.assign(this -> sequence.size(), {});
    for(size_t s = 0; s < this -> sequence.size(); s++ ) {
        auto& seq = this -> sequence[s];
        auto& mask = this -> loss_mask[s];
        mask.assign(seq.size(), 0);
        bool in_role = false;
        size_t counted = 0;
        for(size_t j = 0; j < seq.size(); j++ ) {
            const std::string& w = this -> words[seq[j]];
            mask[j] = in_role;
            if(w.rfind(boundary_prefix, 0) == 0) in_role = (w == role);
            counted += mask[j];
        }
        std::cout << "Loss-Maske " << role << ": Sequenz " << s << ", " << counted << " von " << seq.size() << " Zielen zaehlen\n";
    }
}
