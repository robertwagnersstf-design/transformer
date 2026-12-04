#include "transformer.h"

#ifndef TRANSFORMER_CPP
#define TRANSFORMER_CPP

Transformer::Transformer(size_t d_seq                            ,  
                         size_t d_model                          , 
                         size_t d_heads                          ,  
                         size_t repetitions                      , 
                         std::vector<std::string> dictionary_list, 
                         EmbeddingType type                      ,
                         std::string save_path                   ) :
            d_seq      (d_seq                               ),
            d_model    (d_model                             ),
            d_heads    (d_heads                             ),
            repetitions(repetitions                         ),
            tokenizer  (dictionary_list, d_model, d_seq,type),
            model      (                                    ),
            lm_head    (this -> tokenizer.embeddings, d_seq ),
            save_path  (save_path                           ){
    std::cout << "\nBuilding model for Dimensions " << d_seq << " x " << d_model << " x " << d_heads << " x " << repetitions << "\n";
    for(size_t i = 0; i < this -> repetitions; i++ ) {
        this -> model.push_back(TransformerBlock(d_seq, d_model, d_heads) );
    }
    std::cout <<"Done\n";
};

// Fixed text-storage in Tokenizer, multiple texts
static std::string detokenize(const std::string& text);

void Transformer::run( size_t input_index ) {
    Matrix input = this -> tokenizer.input_token_pe[input_index];
    this -> model[0].forward(input);
    for(size_t i = 1; i < this -> repetitions; i++ ) {
        this -> model[i].forward(this -> model[i-1].block_output);
    }
    this -> lm_head.forward(this -> model[this -> repetitions - 1 ].block_output);
};

// One large sequence of all texts, using start index and length to determine one
void Transformer::run( size_t start, size_t len, size_t seq_idx, float unk_rate ) {
    Matrix input = this -> tokenizer.text_to_input(start, len, unk_rate, this -> boundary_prefix, seq_idx);
    this -> model[0].forward(input);
    for(size_t i = 1; i < this -> repetitions; i++ ) {
        this -> model[i].forward(this -> model[i-1].block_output);
    }
    this -> lm_head.forward(this -> model[this -> repetitions - 1 ].block_output);
};

// Fixed text-storage in Tokenizer, multiple texts, forward pass without dropouts and with temperature
void Transformer::run_generate( size_t input_index ) {
    Matrix input = this -> tokenizer.input_token_pe[input_index];
 
    this -> model[0].forward_predict(input);
    for(size_t i = 1; i < this -> repetitions; i++ ) {
        this -> model[i].forward_predict(this -> model[i-1].block_output);
    }
    this -> lm_head.forward_predict(this -> model[this -> repetitions - 1 ].block_output, tokenizer.sequence[input_index]);
};

// One large sequence of all texts, using start index and length to determine one, forward pass without dropouts and with temperature
void Transformer::run_generate( size_t start, size_t len ) {
    Matrix input = this -> tokenizer.text_to_input(start, len, 0.f, "", 0, false);
    this -> model[0].forward_predict(input);
    for(size_t i = 1; i < this -> repetitions; i++ ) {
        this -> model[i].forward_predict(this -> model[i-1].block_output);
    }
    this -> lm_head.forward_predict(this -> model[this -> repetitions - 1 ].block_output, tokenizer.current_sequence);
};

void Transformer::backprop( size_t start, size_t len ) {
    this -> lm_head.backward(this -> tokenizer.current_sequence, this -> model[this -> repetitions - 1].block_output);
    this -> model[this -> repetitions - 1].backward(this -> lm_head.d_transformer_output);

    for(int i = this -> repetitions - 2; i >= 0; i-- ) {
        this -> model[i].backward(this -> model[i + 1].grad_final);
    }
    this -> tokenizer.backwards(this -> model[0].grad_final);
};

void Transformer::backprop(size_t input_index ) {
    this -> lm_head.backward(this -> tokenizer.sequence[input_index], this -> model[this -> repetitions - 1].block_output);
    this -> model[this -> repetitions - 1].backward(this -> lm_head.d_transformer_output);

    for(int i = this -> repetitions - 2; i >= 0; i-- ) {
        this -> model[i].backward(this -> model[i + 1].grad_final);
    }
    this -> tokenizer.backwards(this -> model[0].grad_final, input_index);
};


float Transformer::calc_loss(std::vector<size_t>&  target) {
    float sum_ln = 0.f;
    size_t count = 0;
    for(size_t i = 0; i < target.size() - 1; i++ ) {
        size_t token_index = target[i + 1];
        if(token_index == 1) continue;
        ++count;
        float val = this -> lm_head.probs_cache(i, token_index);
        if(std::isnan(val) ) {
            std::cout <<"Serious Issue\n";
            throw std::runtime_error("Gradient explosion or something");
        }
        val = val < EPSILON ? EPSILON : val;
        sum_ln -= log( val );
    }
    if(std::isnan(sum_ln) ) {
        std::cout <<"Nur Anzeige \n";
    }
    sum_ln /= float(count > 0 ? count : 1);
    this -> last_loss_count = count;

    return sum_ln;
};

void Transformer::learn() {
    this -> lm_head.learn();
    for(int i = this -> repetitions - 1; i >= 0; i-- ) {
        this -> model[i].learn();
    }
    this -> tokenizer.learn();
};

void Transformer::step() {
    this -> lm_head.step();
    for(int i = this -> repetitions - 1; i >= 0; i-- ) {
        this -> model[i].step();
    }
    this -> tokenizer.step();
};

void Transformer::global_norm_clipping() {
    float global_sum = this -> lm_head.squared_gradient_sum();

    for(int i = this -> repetitions - 1; i >= 0; i-- ) {
        global_sum += this -> model[i].squared_gradient_sum();
    }

    global_sum += this -> tokenizer.squared_gradient_sum();

    if (global_sum > GRADIENT_THRESHOLD) {
        float scale = GRADIENT_THRESHOLD/sqrt(global_sum + EPSILON);
        this -> lm_head.apply_scale(scale);

        for(int i = this -> repetitions - 1; i >= 0; i-- ) {
            this -> model[i].apply_scale(scale);
        }
        this -> tokenizer.apply_scale(scale);
    }
    
};

void Transformer::training_loop() {
    size_t amnt = this -> tokenizer.input_token_pe.size();
    
    this -> run_count = 0;
    size_t run_count_last_loss_impr = 0;
    float best_loss = 1e7;
    bool run = true;

    float loss = 0.f;
    float old_loss = 100.f;
    std::random_device rd;  
    std::mt19937 gen(rd()); 

    std::uniform_int_distribution<> distr(0, this -> tokenizer.sequence.size() - 1); 

    while(run) {
        size_t sample =  distr(gen);
        this -> run(sample);
        this -> backprop(sample);

        loss += this -> calc_loss(this -> tokenizer.sequence[sample]);

        //this -> global_norm_clipping();
        this -> step();
        if( this -> run_count % BATCHSIZE == 0 && this -> run_count > 0 ) {
            this -> learn();
            float new_loss = loss / float(BATCHSIZE);
            float smooth_loss = 0.95f * old_loss + 0.05f * new_loss;
            old_loss = new_loss;

            std::cout <<"\n-------  Loss of Run " << this -> run_count << ": " << new_loss << " - Smooth Loss: " << smooth_loss <<  "--------\n\n";

            if( new_loss < best_loss - .05 ) {
                best_loss = new_loss;
                run_count_last_loss_impr = 0;
                std:: cout << "New Best Loss\n\n";
                std:: cout <<" Doing Prediction\n";
                this -> test_result(this -> lm_head.probs_cache);
                this -> top_k = 3;
                std::cout <<" \nDoing Generalizationtest\n";
                std::cout << this -> generate_text("zwei menschen mit") << "\n";
                this -> top_k = 1;
            } else {
                run_count_last_loss_impr ++;
            }
            if(run_count_last_loss_impr >= MAX_LOSS_NO_IMPR || new_loss < .05 ) {
                run = false;
                this -> save_model(this -> save_path);
            }
            
            loss = 0.f;
        }
        if(!keep_running ) {   
            this -> save_model(this -> save_path);
            this -> run(sample);
            this -> test_result(this -> lm_head.probs_cache);
            break;
        }
        if(this -> run_count % SAVE_FREQUENCY == 0 ) {
            this -> save_model(this -> save_path);
        }
        this -> run_count++;
    }
}

// Testantworten: gierig, einmal gesampelt (Top-p), plausibelste von drei
void Transformer::print_samples() {
    std::vector<std::string> prompts = this -> test_prompts;
    if(prompts.empty()) prompts.push_back(this -> test_prompt);
    size_t k = this -> top_k;
    float p = this -> top_p;
    for(auto& q: prompts) {
        this -> top_k = 1;
        std::string greedy = detokenize(this -> generate_text(q, 40));
        this -> top_k = 40;
        this -> top_p = 0.9f;
        std::string sampled = detokenize(this -> generate_text(q, 40));
        std::string best = detokenize(this -> generate_best(q, 3, 40));
        std::string mmi = detokenize(this -> generate_mmi(q, this -> neutral_prompt, 3, 40));
        std::cout << "  " << q << "\n    gierig:    " << greedy << "\n    gesampelt: " << sampled
                  << "\n    best of 3: " << best << "\n    mmi of 3:  " << mmi << "\n";
    }
    this -> top_k = k;
    this -> top_p = p;
    std::cout << "\n";
}

// Vorwaertslauf ohne Dropout und ohne Sampling-Anpassungen im LM-Head
void Transformer::run_eval( size_t start, size_t len, size_t seq_idx ) {
    Matrix input = this -> tokenizer.text_to_input(start, len, 0.f, this -> boundary_prefix, seq_idx, false);
    this -> model[0].forward_predict(input);
    for(size_t i = 1; i < this -> repetitions; i++ ) {
        this -> model[i].forward_predict(this -> model[i-1].block_output);
    }
    this -> lm_head.forward(this -> model[this -> repetitions - 1 ].block_output);
}

// Mittlerer Loss auf der zurueckgehaltenen Sequenz (sequence[1])
float Transformer::validation_loss() {
    if(this -> tokenizer.sequence.size() < 2) return -1.f;
    auto& val = this -> tokenizer.sequence[1];
    float sum = 0.f;
    size_t n = 0, counted = 0;
    size_t step = std::max(this -> d_seq, (val.size() - this -> d_seq) / VAL_WINDOWS);
    for(size_t start = 0; start + this -> d_seq <= val.size() && n < VAL_WINDOWS; start += step, n++ ) {
        this -> run_eval(start, this -> d_seq, 1);
        sum += this -> calc_loss(this -> tokenizer.current_sequence) * this -> last_loss_count;
        counted += this -> last_loss_count;
    }
    return counted > 0 ? sum / counted : -1.f;
}

void Transformer::training_loop_shuffle() {
    std::cout <<"\nStarting training. Input sequence  processed in shufflemode\n";
    size_t amnt = this -> tokenizer.input_token_pe.size();
    
    this -> run_count = 0;
    size_t run_count_last_loss_impr = 0;
    float best_loss = 1e7;
    size_t bad_evals = 0;
    bool has_val = this -> tokenizer.sequence.size() > 1;
    bool run = true;

    float loss = 0.f;
    size_t loss_count = 0;
    float old_loss = -1.f;
    std::cout << "Lernrate: " << Adam::lr << (has_val ? ", Abbruch nach Validation Loss\n" : "\n");

    std::random_device rd1;  
    std::mt19937 gen(rd1());

    std::uniform_int_distribution<> distr_start(0, this -> tokenizer.sequence[0].size() - 1 - this -> d_seq); 
    std::uniform_int_distribution<> distr_end  (12, this -> d_seq - 1); 

    // Haelfte der Fenster beginnt an einer Grenze
    std::vector<size_t> boundary_starts;
    auto& full = this -> tokenizer.sequence[0];
    for(size_t i = 0; i + this -> d_seq < full.size(); i++ ) {
        if(this -> is_boundary(this -> tokenizer.words[full[i]])) boundary_starts.push_back(i);
    }
    std::cout << "Grenzen ('" << this -> boundary_prefix << "') im Text: " << boundary_starts.size() << "\n";
    std::uniform_int_distribution<size_t> distr_boundary(0, boundary_starts.empty() ? 0 : boundary_starts.size() - 1);

    while(run) {
        size_t sample_start = (!boundary_starts.empty() && gen() % 2) ? boundary_starts[distr_boundary(gen)] : distr_start(gen);
        size_t sample_len   =  distr_end  (gen);
        this -> run(sample_start, sample_len);
       
        this -> backprop(sample_start, sample_len);

        loss += this -> calc_loss(this -> tokenizer.current_sequence) * this -> last_loss_count;
        loss_count += this -> last_loss_count;

        //this -> global_norm_clipping();
        this -> step();
        if( this -> run_count % BATCHSIZE == 0 && this -> run_count > 0 ) {
            this -> learn();
            float new_loss = loss / float(loss_count > 0 ? loss_count : 1);
            float smooth_loss = old_loss < 0.f ? new_loss : 0.95f * old_loss + 0.05f * new_loss;
            old_loss = smooth_loss;

            std::cout <<"\n-------  Loss of Run " << this -> run_count << ": " << new_loss << " - Smooth Loss: " << smooth_loss <<  "--------\n\n";

            if( smooth_loss < best_loss - .05 ) {
                best_loss = smooth_loss;
                run_count_last_loss_impr = 0;
                std:: cout << "New Best Loss detected\n\n";
                std:: cout <<"Doing Prediction from last Sample\n";
                this -> test_result(this -> lm_head.probs_cache);

                std::cout <<" \nDoing Generalizationtest with new Sequence\n";
                std::cout << detokenize(this -> generate_text(this -> test_prompt)) << "\n";
            } else {
                run_count_last_loss_impr ++;
            }
            if( has_val && this -> run_count % (BATCHSIZE * VAL_FREQUENCY) == 0 ) {
                float val_loss = this -> validation_loss();
                std::cout << "=======  Validation Loss: " << val_loss << " (bisher bester: " << std::min(this -> best_val, val_loss) << ")  =======\n\n";
                this -> print_samples();
                if(val_loss < this -> best_val) {
                    this -> best_val = val_loss;
                    bad_evals = 0;
                    this -> save_model(this -> save_path + "_best");
                } else if(++bad_evals >= LR_PATIENCE) {
                    bad_evals = 0;
                    if(Adam::lr > ALPHA_MIN * 1.001f) {
                        Adam::lr = std::max(Adam::lr * 0.5f, ALPHA_MIN);
                        std::cout << "=======  Keine Verbesserung, Lernrate gesenkt auf " << Adam::lr << "  =======\n\n";
                    } else {
                        std::cout << "=======  Keine Verbesserung bei minimaler Lernrate, Training beendet  =======\n\n";
                        run = false;
                        this -> save_model(this -> save_path);
                    }
                }
            }
            if( !has_val && (run_count_last_loss_impr >= MAX_LOSS_NO_IMPR || new_loss < .05) ) {
                run = false;
                this -> save_model(this -> save_path);
            }
            
            loss = 0.f;
            loss_count = 0;
        }
        if(!keep_running ) {   
            this -> save_model(this -> save_path);
            this -> run(sample_start, sample_len);
            this -> test_result(this -> lm_head.probs_cache);
            break;
        }
        if(this -> run_count % SAVE_FREQUENCY == 0 ) {
            this -> save_model(this -> save_path);
        }
        this -> run_count++;
    }
}


void Transformer::feed(std::string text ) {
    this -> tokenizer.text_to_input(text);
};
bool Transformer::is_boundary(const std::string& word) {
    return !this -> boundary_prefix.empty() && word.rfind(this -> boundary_prefix, 0) == 0;
}

std::string Transformer::generate_text(std::string query, size_t max_tokens) {
    std::vector<std::string> tokens;

    std::string clean = this -> tokenizer.bpe_encode(Tokenizer::prepare_tokensplit(query));
    Tokenizer::split(clean, tokens, " ");
    if(tokens.empty()) return "";

    std::string answer;
    this -> gen_logprob = 0.;
    this -> gen_tokens = 0;
    if(max_tokens == 0) max_tokens = this -> d_seq;

    // Wortgruppen aus frueheren Repliken des Sprechers sammeln (ohne Rollen-Tokens)
    const size_t ng = this -> no_repeat;
    std::unordered_map<std::string, std::vector<std::string>> seen;   // Praefix -> gesperrte Folgetokens
    auto add_ngrams = [&](const std::vector<std::string>& seg) {
        if(ng < 2 || seg.size() < ng) return;
        for(size_t i = 0; i + ng <= seg.size(); i++ ) {
            std::string key;
            for(size_t j = i; j + 1 < i + ng; j++ ) key += seg[j] + " ";
            seen[key].push_back(seg[i + ng - 1]);
        }
    };
    if(ng >= 2) {
        std::vector<std::string> seg;
        bool in_speaker = false;
        for(size_t i = 0; i + 1 < tokens.size(); i++ ) {   // letztes Token ist das Rollen-Token der neuen Antwort
            if(this -> is_boundary(tokens[i])) {
                if(in_speaker) add_ngrams(seg);
                seg.clear();
                in_speaker = tokens[i] == this -> speaker;
            } else if(in_speaker) {
                seg.push_back(tokens[i]);
            }
        }
        if(in_speaker) add_ngrams(seg);
    }
    std::vector<std::string> produced;

    for(size_t n = 0; n < max_tokens; n++ ) {
        if(tokens.size() > this -> d_seq - 1) {
            tokens.erase(tokens.begin(), tokens.end() - (this -> d_seq - 1));
        }
        this -> banned_next.clear();
        if(ng >= 2 && produced.size() + 1 >= ng) {
            std::string key;
            for(size_t j = produced.size() + 1 - ng; j < produced.size(); j++ ) key += produced[j] + " ";
            auto it = seen.find(key);
            if(it != seen.end()) {
                for(auto& w: it -> second) {
                    auto d = this -> tokenizer.dictionary.find(w);
                    if(d != this -> tokenizer.dictionary.end()) this -> banned_next.push_back(d -> second);
                }
            }
        }
        std::string context;
        for(auto& w: tokens) context += (context.empty() ? "" : " ") + w;

        std::string word = this -> predict_word(context, tokens.size() - 1);
        if(word == "^" || this -> is_boundary(word)) break;

        answer += (answer.empty() ? "" : " ") + word;
        tokens.push_back(word);
        produced.push_back(word);
        if(ng >= 2 && produced.size() >= ng) add_ngrams({produced.end() - ng, produced.end()});
    }
    this -> banned_next.clear();
    return answer;
}
std::string Transformer::predict_word(std::string text, size_t row ){
    this -> tokenizer.text_to_input(text);
    
    size_t new_indx = tokenizer.sequence.size() - 1 ;

    this -> run_generate(new_indx);
    float remaining = 0.f;
    for(size_t c = 0; c < this -> lm_head.probs_cache.cols; c++ ) remaining += this -> lm_head.probs_cache(row, c);
    for(size_t id: this -> banned_next) {
        remaining -= this -> lm_head.probs_cache(row, id);
    }
    if(remaining > 1e-6f) {
        for(size_t id: this -> banned_next) this -> lm_head.probs_cache(row, id) = 0.f;
    }
    // Wir suchen das Ende des tatsächlichen Textes im Buffer
    size_t next_token_idx = this -> top_k == 1 ? this -> predict(this->lm_head.probs_cache, row ) :
                                                 this -> predict_k(this -> lm_head.probs_cache, row, this -> top_k, this -> top_p);
    this -> gen_logprob += std::log(std::max(1e-12f, this -> lm_head.probs_cache(row, next_token_idx)));
    this -> gen_tokens++;
    this -> tokenizer.pop_last();
    return this->word_from_index(next_token_idx);
}

void Transformer::test_result(Matrix& r) {
    std::cout << "Prediction: ";
    for(size_t i = 0; i < r.rows; i++ ) {
        size_t token_index = this -> top_k == 1 ? this -> predict(r,i) : this -> predict_k(r, i, this -> top_k);
        std::string word = this -> word_from_index(token_index);
        if(word == "#") return;
        std::cout << word << " ";
    }
    std::cout << "\n";
}

size_t Transformer::predict(Matrix& res, size_t row_idx ) {
    float max = -100000;
    size_t max_idx = 0;
    float sum = 0.f;
    row_idx = row_idx < 0 ? res.rows - 1 : row_idx;
    for(size_t i = 1; i < res.cols; i++) {
        float x = res(row_idx, i);
        sum += x;

        if( x > max) {
            max = x;
            max_idx = i;
        }
    }
    //std::cout << "MaxIDX: " << max_idx <<" - Prop: " << max << "\n";
    return max_idx;
};

// Plausibelste von n gesampelten Antworten: hoechste mittlere Log-Wahrscheinlichkeit inkl. Endetoken
std::string Transformer::generate_best(const std::string& query, size_t n, size_t max_tokens) {
    std::string best;
    double best_score = -1e30;
    for(size_t i = 0; i < std::max<size_t>(n, 1); i++ ) {
        std::string answer = this -> generate_text(query, max_tokens);
        double score = this -> gen_logprob / std::max<size_t>(this -> gen_tokens, 1);
        if(score > best_score) {
            best_score = score;
            best = answer;
        }
    }
    return best;
}

// Mittlere Log-Wahrscheinlichkeit der Antwort-Tokens (plus Endetoken) hinter dem Kontext, ohne Temperatur
double Transformer::answer_logprob(const std::string& context, const std::string& answer) {
    std::string ctx_clean = context;
    std::vector<std::string> ctx, ans;
    Tokenizer::split(this -> tokenizer.bpe_encode(Tokenizer::prepare_tokensplit(ctx_clean)), ctx, " ");
    Tokenizer::split(answer, ans, " ");
    ans.push_back("<faust>");

    auto id = [this](const std::string& t) {
        auto it = this -> tokenizer.dictionary.find(t);
        return it != this -> tokenizer.dictionary.end() ? it -> second : size_t(0);
    };
    std::vector<size_t> ids;
    for(auto& t: ctx) ids.push_back(id(t));
    size_t first = ids.size();
    for(auto& t: ans) ids.push_back(id(t));
    if(ids.size() > this -> d_seq) {
        size_t cut = ids.size() - this -> d_seq;
        ids.erase(ids.begin(), ids.begin() + cut);
        first = first > cut ? first - cut : 1;
    }
    first = std::max<size_t>(first, 1);

    this -> tokenizer.sequence.push_back(ids);
    this -> run_eval(0, ids.size(), this -> tokenizer.sequence.size() - 1);
    double sum = 0.;
    for(size_t i = first; i < ids.size(); i++ ) {
        sum += std::log(std::max(1e-12f, this -> lm_head.probs_cache(i - 1, ids[i])));
    }
    this -> tokenizer.sequence.pop_back();
    return sum / (ids.size() - first);
}

// n Antworten sampeln, Bewertung: passt zur Frage, aber nicht zu jeder Frage
std::string Transformer::generate_mmi(const std::string& query, const std::string& neutral, size_t n,
                                      size_t max_tokens, float lambda) {
    std::string best;
    double best_score = -1e30;
    for(size_t i = 0; i < std::max<size_t>(n, 1); i++ ) {
        std::string answer = this -> generate_text(query, max_tokens);
        if(answer.empty()) continue;
        double score = this -> answer_logprob(query, answer) - lambda * this -> answer_logprob(neutral, answer);
        if(score > best_score) {
            best_score = score;
            best = answer;
        }
    }
    return best;
}

size_t Transformer::predict_k(Matrix& res, size_t row_idx, size_t k, float p ) {
    std::vector<size_t> max_k;

    std::vector<std::pair<float, int>> indexed_row(res.cols);
    for(int i = 0; i < res.cols; ++i) {
        indexed_row[i] = {res(row_idx, i), i};
    }
    indexed_row[0].first = 0.f;

    std::sort(indexed_row.begin(), indexed_row.end(), [](std::pair<float, int> i, std::pair<float, int> j) { return (j<i); });
    std::vector<std::pair<float, int>> top_k;
    float cumulative = 0.f;
    for(size_t i = 0; i < k && i < indexed_row.size(); i++) {
        top_k.push_back(indexed_row[i]);
        cumulative += indexed_row[i].first;
        if(p > 0.f && cumulative >= p) break;
    }

    float sum = 0;

    for(auto& v: top_k) sum += v.first;
    for(auto& v: top_k) v.first /= sum;

    std::random_device rd;
    std::mt19937 gen(rd());
    std::vector<float> weights;
    
    for(auto& p : top_k) weights.push_back(p.first);

    std::discrete_distribution<int> dist(weights.begin(), weights.end());
    size_t chosen_idx = top_k[dist(gen)].second;
    return chosen_idx;
};

std::string Transformer::word_from_index(size_t index) {
    return this -> tokenizer.words[index];
}
void Transformer::generate_chunks_from_text(std::string&  text) {
    this -> tokenizer.generate_chunks_from_text(text);
    //his -> lm_head.embeddings = this -> tokenizer.embeddings;
}

static std::string detokenize(const std::string& text) {
    std::vector<std::string> tokens;
    Tokenizer::split(text, tokens, " ");
    const std::string attach = ".,!?;:)";
    std::string out;
    bool continues = false;
    for(auto t: tokens) {
        bool glue = continues || (t.size() == 1 && attach.find(t[0]) != std::string::npos);
        continues = t.size() > 2 && t.compare(t.size() - 2, 2, "@@") == 0;
        if(continues) t.resize(t.size() - 2);
        if(!out.empty() && !glue && out.back() != '(') out += " ";
        out += t;
    }
    return out;
}

// Eine Antwort im gewaehlten Modus (roh, noch nicht detokenisiert)
std::string Transformer::respond(const std::string& mode, size_t n, const std::string& history, const std::string& neutral) {
    if(mode == "gierig") {
        size_t k = this -> top_k;
        this -> top_k = 1;
        std::string answer = this -> generate_text(history);
        this -> top_k = k;
        return answer;
    }
    if(mode == "best") return this -> generate_best(history, n);
    if(mode == "mmi")  return this -> generate_mmi(history, neutral, n);
    return this -> generate_text(history);
}

static void chat_help() {
    std::cout << "  /neu                     Gespraech neu beginnen\n"
              << "  /modus gierig|sample     Auswahlverfahren\n"
              << "  /modus best N | mmi N    N Antworten sampeln, beste nehmen\n"
              << "  /temp X  /top_p X  /top_k N\n"
              << "  /sperre N                Wortgruppen aus N Stuecken nicht wiederholen, 0 = aus\n"
              << "  /vergleich TEXT          TEXT mit allen Modi beantworten, ohne den Verlauf zu aendern\n"
              << "  /status  /hilfe\n";
}

void Transformer::chat(const std::string& user_role, const std::string& bot_role) {
    bool dialog = !user_role.empty() && !bot_role.empty();
    if(dialog) this -> speaker = bot_role;
    std::string mode = !this -> chat_mode.empty() ? this -> chat_mode : (this -> best_of > 1 ? "best" : "sample");
    size_t n = std::max<size_t>(this -> best_of, 1);
    auto status = [&]() {
        std::cout << "  Modus " << mode << ((mode == "best" || mode == "mmi") ? " " + std::to_string(n) : "")
                  << ", Temperatur " << 1.f / this -> lm_head.inv_temperature
                  << ", top_p " << this -> top_p << ", top_k " << this -> top_k
                  << ", Sperre " << this -> no_repeat << "\n";
    };

    std::cout << "AI Chat!" <<"\n";
    if(dialog) std::cout << "(Du sprichst als " << user_role << ", /neu startet das Gespraech neu, /hilfe zeigt alle Befehle)\n";
    status();
    std::string input;
    std::string history;
    while(true) {
        std::cout << user_role << " ";
        if (!std::getline(std::cin, input)) {
            break; // Falls EOF (Strg+D) gedrückt wird
        }

        if (input.empty()) continue; 

        if (input[0] == '/') {
            std::istringstream cmd(input);
            std::string name, arg;
            cmd >> name;
            if (name == "/neu") { history.clear(); continue; }
            if (name == "/hilfe") { chat_help(); continue; }
            if (name == "/status") { status(); continue; }
            if (name == "/modus" && cmd >> arg && (arg == "gierig" || arg == "sample" || arg == "best" || arg == "mmi")) {
                mode = arg;
                size_t k;
                if (cmd >> k && k > 0) n = k;
                status();
                continue;
            }
            float x;
            if (name == "/temp" && cmd >> x && x > 0.f) { this -> lm_head.inv_temperature = 1.f / x; status(); continue; }
            if (name == "/top_p" && cmd >> x && x >= 0.f && x <= 1.f) { this -> top_p = x; status(); continue; }
            if (name == "/top_k" && cmd >> x && x >= 1.f) { this -> top_k = size_t(x); status(); continue; }
            if (name == "/sperre" && cmd >> x && x >= 0.f) { this -> no_repeat = size_t(x); status(); continue; }
            if (name == "/vergleich" && dialog) {
                std::string text;
                std::getline(cmd, text);
                if (text.empty()) { std::cout << "  /vergleich TEXT\n"; continue; }
                std::string query = history + " " + user_role + " " + text + " " + bot_role;
                std::string neutral = history + " " + user_role + " " + bot_role;
                for (auto [m, cnt] : std::vector<std::pair<std::string, size_t>>{{"gierig", 1}, {"sample", 1}, {"best", n}, {"mmi", n}}) {
                    std::cout << "  " << m << ": " << detokenize(this -> respond(m, cnt, query, neutral)) << "\n";
                }
                std::cout << "\n";
                continue;
            }
            std::cout << "  Unbekannter Befehl, /hilfe zeigt alle Befehle\n";
            continue;
        }

        if (!dialog) {
            std::cout << detokenize(this -> generate_text(input)) << "\n\n";
            continue;
        }

        std::string neutral = history + " " + user_role + " " + bot_role;
        history += " " + user_role + " " + input + " " + bot_role;
        std::string answer = detokenize(this -> respond(mode, n, history, neutral));
        history += " " + answer;
        std::cout << bot_role << " " << answer << "\n\n";
    }
}

void Transformer::save_model(const std::string& filename) {
    std::ofstream out_meta(filename +".meta");
    if (!out_meta) throw std::runtime_error("Could not open file for saving! - " + filename );

    std::ofstream out_model(filename +".model", std::ios::binary);
    if (!out_model) throw std::runtime_error("Could not open file for saving!");

    out_meta << this -> d_seq << "," << this -> d_heads << "," << this -> d_model<<  "," << this -> repetitions << "," << this -> tokenizer.embeddingtype << "," << this -> tokenizer.adam.t << "," << this -> boundary_prefix <<"\n";
    for (size_t i = 3; i < this -> tokenizer.words.size(); i++) { 
        out_meta << this -> tokenizer.words[i].length() << " " << this -> tokenizer.words[i] << "\n";
    }
    out_meta.close();

    std::ofstream out_state(filename + ".state");
    out_state << this -> best_val << " " << Adam::lr << "\n";

    this -> tokenizer.embeddings.save(out_model);
    this -> tokenizer.adam.m.save(out_model);
    this -> tokenizer.adam.v.save(out_model);

    for(auto m: this -> model) {
        m.ln_attention.beta.save(out_model);
        m.ln_attention.gamma.save(out_model);
        m.ln_attention.adam_beta.m.save(out_model);
        m.ln_attention.adam_beta.v.save(out_model);
        m.ln_attention.adam_gamma.m.save(out_model);
        m.ln_attention.adam_gamma.v.save(out_model);

        m.mha.w0.save(out_model);
        m.mha.b_w0.save(out_model);
        m.mha.adam_w0.m.save(out_model);
        m.mha.adam_w0.v.save(out_model);
        m.mha.adam_bw0.m.save(out_model);
        m.mha.adam_bw0.v.save(out_model);

        m.mha.w_k.save(out_model);
        m.mha.b_k.save(out_model);
        m.mha.adam_k.m.save(out_model);
        m.mha.adam_k.v.save(out_model);
        m.mha.adam_bk.m.save(out_model);
        m.mha.adam_bk.v.save(out_model);
        
        m.mha.w_q.save(out_model);
        m.mha.b_q.save(out_model);
        m.mha.adam_q.m.save(out_model);
        m.mha.adam_q.v.save(out_model);
        m.mha.adam_bq.m.save(out_model);
        m.mha.adam_bq.v.save(out_model);

        m.mha.w_v.save(out_model);
        m.mha.b_v.save(out_model);
        m.mha.adam_v.m.save(out_model);
        m.mha.adam_v.v.save(out_model);
        m.mha.adam_bv.m.save(out_model);
        m.mha.adam_bv.v.save(out_model);

        m.expansion.w.save(out_model);
        m.expansion.adam.m.save(out_model);
        m.expansion.adam.v.save(out_model);
        m.expansion.bias.save(out_model);
        m.expansion.adam_b.m.save(out_model);
        m.expansion.adam_b.v.save(out_model);

        m.final.w.save(out_model);
        m.final.adam.m.save(out_model);
        m.final.adam.v.save(out_model);
        m.final.bias.save(out_model);
        m.final.adam_b.m.save(out_model);
        m.final.adam_b.v.save(out_model);

         m.ln_ffn.beta.save(out_model);
         m.ln_ffn.gamma.save(out_model);
         m.ln_ffn.adam_beta.m.save(out_model);
         m.ln_ffn.adam_beta.v.save(out_model);
         m.ln_ffn.adam_gamma.m.save(out_model);
         m.ln_ffn.adam_gamma.v.save(out_model);
    }
}


#endif