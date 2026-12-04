// Numerischer Gradientencheck (Finite Differences gegen backprop).
// Build im Projektroot:
//   g++ -O2 -fopenmp -std=c++17 -DGRADCHECK -Isrc src/gradcheck.cpp src/linear_algebra/matrix.cpp src/token/tokenizer.cpp src/transformer/*.cpp -o gradcheck
// -DGRADCHECK macht die ReLU linear, sonst erzeugen Knicke Ausreißer in der Finiten Differenz.
// Erwartung: max rel err in beiden Läufen bei wenigen Prozent (float-Rauschen).
#include "transformer/transformer.h"

std::atomic<bool> keep_running(true);
std::vector<size_t> seq;

double loss(Transformer& t) {
    t.run(0, seq.size());
    double L = 0;
    auto& cs = t.tokenizer.current_sequence;
    for (size_t i = 0; i + 1 < cs.size(); i++) L -= std::log((double)t.lm_head.probs_cache(i, cs[i + 1]));
    return L;
}

void check(const char* name, Transformer& t, Matrix& W, Matrix& G) {
    loss(t);
    t.backprop(0, seq.size());
    Matrix grad = G.copy();
    std::vector<double> rel;
    std::mt19937 g(1);
    for (int k = 0; k < 16; k++) {
        size_t i = g() % W.rows, j = g() % W.cols;
        float o = W(i, j), h = 1e-2f;
        W(i, j) = o + h; double lp = loss(t);
        W(i, j) = o - h; double lm = loss(t);
        W(i, j) = o;
        double num = (lp - lm) / (2 * h), an = grad(i, j);
        rel.push_back(std::fabs(num - an) / std::max(1e-3, std::fabs(num) + std::fabs(an)));
    }
    std::sort(rel.begin(), rel.end());
    printf("  %-24s median rel err %.3f   max %.3f\n", name, rel[rel.size() / 2], rel.back());
}

int main() {
    for (int perturb = 0; perturb < 2; perturb++) {
        std::vector<std::string> v = {"a", "b", "c", "d", "e", "f", "g"};
        Transformer t(6, 8, 2, 2, v);
        seq = {3, 4, 5, 6, 7, 8};
        t.tokenizer.sequence = {seq};
        if (perturb) {
            std::mt19937 g(7);
            std::normal_distribution<float> n(0, 0.5);
            for (auto& b : t.model)
                for (Matrix* m : {&b.ln_attention.gamma, &b.ln_attention.beta, &b.ln_ffn.gamma, &b.ln_ffn.beta})
                    for (size_t j = 0; j < m->cols; j++) (*m)(0, j) += n(g);
        }
        printf(perturb ? "gamma/beta gestoert:\n" : "gamma=1, beta=0:\n");
        auto& b = t.model[0];
        check("block0 ln_att.gamma", t, b.ln_attention.gamma, b.ln_attention.d_gamma);
        check("block0 ln_att.beta",  t, b.ln_attention.beta,  b.ln_attention.d_beta);
        check("block0 mha.w_q",      t, b.mha.w_q,            b.mha.d_wq);
        check("block0 mha.w_v",      t, b.mha.w_v,            b.mha.d_wv);
        check("block0 expansion.w",  t, b.expansion.w,        b.expansion.d_w);
        check("block1 ln_ffn.gamma", t, t.model[1].ln_ffn.gamma, t.model[1].ln_ffn.d_gamma);
    }
}
