#include <iostream>
#include <vector>
#include <filesystem>
#include "linear_algebra/matrix.h"
#include "token/tokenizer.h"
#include "transformer/transformer.h"

#ifdef _OPENMP
    #include <omp.h>
#endif

std::atomic<bool> keep_running(true);

static std::string read_file(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) {
        std::cerr << "Fehler: Datei konnte nicht geöffnet werden: " << path << "\n";
        std::exit(1);
    }
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main() {
    // Projektkonfiguration
    std::string train_path      = "/workspaces/DevC/text/faust_ft_train.txt";
    std::string val_path        = "/workspaces/DevC/text/faust_ft_val.txt";   // leer lassen -> keine Validierung
    std::string bpe_path        = "/workspaces/DevC/text/gerdracor_merges.txt"; // leer lassen -> Wortebene
    std::string model_dir       = "/workspaces/DevC/models/faust_ft";
    std::string boundary_prefix = "<";          // leer lassen -> "#"
    std::string user_role       = "<faust>";    // leer lassen -> Chat ohne Rollen
    std::string bot_role        = "<mephisto>";
    std::string loss_role       = "<mephisto>";         // "<mephisto>": Loss nur auf dessen Repliken (Feintuning)

    // Netz: Kontext, d_model, Heads, Bloecke
    size_t d_seq = 256, d_model = 256, d_heads = 8, blocks = 8;

    std::string model_path = model_dir + "/model";
    std::signal(SIGINT, Transformer::signal_handler);

    std::string txt = read_file(train_path);
    std::filesystem::create_directories(model_dir);

    // Vorhandenes Modell fortsetzen (nutzt dessen gespeicherte Grenze), sonst neu anlegen
    bool resume = std::filesystem::exists(model_path + ".meta");
    std::vector<std::string> token;
    if (!resume) Tokenizer::get_token(token, txt);

    Transformer goethe = resume ? Transformer::load_model(model_path, true)
                                : Transformer(d_seq, d_model, d_heads, blocks, token, EmbeddingType::ByWord, model_path);
    if (!resume && !boundary_prefix.empty()) goethe.boundary_prefix = boundary_prefix;
    if (!bpe_path.empty() && !goethe.tokenizer.load_bpe(bpe_path)) {
        std::cerr << "Fehler: BPE-Datei konnte nicht geöffnet werden: " << bpe_path << "\n";
        return 1;
    }

    if (!user_role.empty() && !bot_role.empty()) {
        goethe.test_prompt = user_role + " wer bist du ? " + bot_role;
        for (auto q : {"wer bist du ?", "was willst du von mir ?", "warum lachst du ?"}) {
            goethe.test_prompts.push_back(user_role + " " + q + " " + bot_role);
        }
    }

    goethe.tokenizer.store_as_one_sequence(txt);
    if (!val_path.empty()) {
        std::string val = read_file(val_path);
        goethe.tokenizer.store_as_one_sequence(val);
    }
    if (!loss_role.empty()) goethe.tokenizer.build_loss_mask(loss_role, goethe.boundary_prefix);
    //goethe.training_loop_shuffle();

    goethe.top_k = 40;
    goethe.top_p = 0.9f;
    goethe.best_of = 5;
    goethe.chat(user_role, bot_role);

    return 0;
}
