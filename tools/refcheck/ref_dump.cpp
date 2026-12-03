// Reference side of scripts/refcheck.sh: stock llama.cpp on the same GGUF and the same token ids as inky.
//
//   ref_dump tokenize MODEL TEXT_FILE [special=0|1]   token ids of the text, one per line (no BOS)
//   ref_dump detok MODEL IDS_FILE                     the ids rendered back to text (control tokens spelled out)
//   ref_dump logits MODEL IDS_FILE OUT [options]      teacher-forced rows of the prompt, then a greedy continuation
//
// logits: IDS_FILE is the prompt. The prompt is decoded in batches (only the dumped rows ask for logits), then the
// model continues greedily (raw argmax, no sampler) for --gen tokens, each fed back as a one-token batch. Written:
//   OUT.tokens  prompt + continuation ids, one per line
//   OUT.pos     the dumped positions, ascending: every --stride-th prompt position, the last prompt position, and
//               each continuation position whose row picked the next continuation token
//   OUT.logits  one little-endian f32 row of n_vocab per dumped position (the model's own output, softcap included)
//   OUT.meta    n_prompt, n_gen, n_vocab, settings
// options: --gen N (64) --stride S (256) --batch B (2048) --ubatch U (512) --kv f16|q8_0 (f16) --fa on|off|auto (auto)
//          --ctx C (prompt + gen + 64, at least 4096)
//          --cpu 1  run on the CPU backend (no Metal): an independent arithmetic path, for the noise floor
//          --nll FILE  also write "pos nll" for every prompt position: the NLL of the real next prompt token
//          --force TOKENS  follow the continuation in TOKENS (an OUT.tokens) instead of greedy, so rows line up
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static void quiet_log(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN) std::fputs(text, stderr);
}

static std::vector<llama_token> read_ids(const char * path) {
    std::ifstream f(path);
    std::vector<llama_token> v;
    long x;
    while (f >> x) v.push_back(static_cast<llama_token>(x));
    return v;
}

static llama_model * load(const char * path, bool vocab_only, bool cpu = false) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = cpu ? 0 : 999;
    mp.vocab_only = vocab_only;
    llama_model * m = llama_model_load_from_file(path, mp);
    if (!m) {
        std::fprintf(stderr, "ref_dump: cannot load %s\n", path);
        std::exit(1);
    }
    return m;
}

static std::string piece(const llama_vocab * vocab, llama_token t) {
    std::vector<char> buf(256);
    int n = llama_token_to_piece(vocab, t, buf.data(), static_cast<int32_t>(buf.size()), 0, true);
    if (n < 0) {
        buf.resize(static_cast<size_t>(-n));
        n = llama_token_to_piece(vocab, t, buf.data(), static_cast<int32_t>(buf.size()), 0, true);
    }
    return std::string(buf.data(), static_cast<size_t>(std::max(n, 0)));
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: ref_dump tokenize|detok|logits MODEL FILE [OUT] [options]\n");
        return 2;
    }
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    std::string mode = argv[1];
    if (mode == "tokenize" || mode == "detok") {
        llama_model * model = load(argv[2], true);
        const llama_vocab * vocab = llama_model_get_vocab(model);
        if (mode == "tokenize") {
            std::ifstream f(argv[3], std::ios::binary);
            std::stringstream ss;
            ss << f.rdbuf();
            std::string text = ss.str();
            bool special = argc > 4 && std::atoi(argv[4]) != 0;
            int n = -llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), nullptr, 0, false, special);
            std::vector<llama_token> toks(static_cast<size_t>(n));
            if (llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), toks.data(), n, false, special) != n) {
                std::fprintf(stderr, "ref_dump: tokenize failed\n");
                return 1;
            }
            for (llama_token t : toks) std::printf("%d\n", t);
        } else {
            std::string s;
            for (llama_token t : read_ids(argv[3])) s += piece(vocab, t);
            std::fwrite(s.data(), 1, s.size(), stdout);
        }
        llama_model_free(model);
        return 0;
    }
    if (mode != "logits" || argc < 5) {
        std::fprintf(stderr, "ref_dump: unknown mode %s\n", mode.c_str());
        return 2;
    }
    std::string out = argv[4];
    int n_gen = 64, stride = 256, n_batch = 2048, n_ubatch = 512, n_ctx_arg = 0;
    std::string kv = "f16", fa = "auto", force, nll_path;
    bool cpu = false;
    for (int i = 5; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--gen") n_gen = std::atoi(v.c_str());
        else if (k == "--stride") stride = std::atoi(v.c_str());
        else if (k == "--batch") n_batch = std::atoi(v.c_str());
        else if (k == "--ubatch") n_ubatch = std::atoi(v.c_str());
        else if (k == "--kv") kv = v;
        else if (k == "--fa") fa = v;
        else if (k == "--ctx") n_ctx_arg = std::atoi(v.c_str());
        else if (k == "--force") force = v;
        else if (k == "--nll") nll_path = v;
        else if (k == "--cpu") cpu = v == "1";
        else {
            std::fprintf(stderr, "ref_dump: unknown option %s\n", k.c_str());
            return 2;
        }
    }
    std::vector<llama_token> toks = read_ids(argv[3]);
    const int n = static_cast<int>(toks.size());
    if (n < 1 || n_gen < 1 || stride < 1) {
        std::fprintf(stderr, "ref_dump: empty prompt or bad --gen/--stride\n");
        return 2;
    }
    std::vector<llama_token> forced;
    if (!force.empty()) {
        forced = read_ids(force.c_str());
        if (static_cast<int>(forced.size()) < n + n_gen || !std::equal(toks.begin(), toks.end(), forced.begin())) {
            std::fprintf(stderr, "ref_dump: --force %s does not extend this prompt by %d tokens\n", force.c_str(), n_gen);
            return 2;
        }
    }
    llama_model * model = load(argv[2], false, cpu);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int nv = llama_vocab_n_tokens(vocab);
    auto cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(n_ctx_arg > 0 ? n_ctx_arg : std::max(4096, n + n_gen + 64));
    cp.n_batch = static_cast<uint32_t>(n_batch);
    cp.n_ubatch = static_cast<uint32_t>(n_ubatch);
    cp.n_seq_max = 1;
    if (cpu) {
        cp.n_threads = 16;
        cp.n_threads_batch = 16;
    }
    if (kv == "q8_0") {
        cp.type_k = GGML_TYPE_Q8_0;
        cp.type_v = GGML_TYPE_Q8_0;
    } else if (kv != "f16") {
        std::fprintf(stderr, "ref_dump: --kv f16|q8_0\n");
        return 2;
    }
    if (fa == "on") cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    else if (fa == "off") cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        std::fprintf(stderr, "ref_dump: cannot create a context of %u\n", cp.n_ctx);
        return 1;
    }
    std::vector<int> pos;
    for (int p = stride - 1; p < n - 1; p += stride) pos.push_back(p);
    pos.push_back(n - 1);
    std::vector<char> want(static_cast<size_t>(n), 0);
    for (int p : pos) want[static_cast<size_t>(p)] = 1;

    std::FILE * fl = std::fopen((out + ".logits").c_str(), "wb");
    if (!fl) {
        std::fprintf(stderr, "ref_dump: cannot write %s.logits\n", out.c_str());
        return 1;
    }
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    std::vector<float> last(static_cast<size_t>(nv));
    std::FILE * fn = nll_path.empty() ? nullptr : std::fopen(nll_path.c_str(), "w");
    const std::vector<llama_token> prompt = toks;
    auto run = [&](int p0, int cnt, const llama_token * t, bool all_rows) -> bool {
        llama_batch_ext_clear(batch);
        std::vector<std::pair<int, int>> outs;
        for (int i = 0; i < cnt; i++) {
            int idx = llama_batch_ext_add_token(batch, 0, t[i]);
            llama_pos p = p0 + i;
            llama_batch_ext_set_pos(batch, idx, &p);
            bool o = all_rows || want[static_cast<size_t>(p0 + i)] || (fn && p0 + i + 1 < n);
            if (o) {
                llama_batch_ext_set_output_logits(batch, idx, true);
                outs.push_back({idx, p0 + i});
            }
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
            std::fprintf(stderr, "ref_dump: decode failed at %d\n", p0);
            return false;
        }
        for (auto [idx, p] : outs) {
            const float * row = llama_get_logits_ith(ctx, idx);
            if (!row) {
                std::fprintf(stderr, "ref_dump: no logits for position %d\n", p);
                return false;
            }
            if (fn && p + 1 < n) {
                double m = row[0];
                for (int v = 1; v < nv; v++) m = std::max(m, static_cast<double>(row[v]));
                double se = 0;
                for (int v = 0; v < nv; v++) se += std::exp(row[v] - m);
                std::fprintf(fn, "%d %.6f\n", p, m + std::log(se) - row[prompt[static_cast<size_t>(p + 1)]]);
            }
            if (!all_rows && !want[static_cast<size_t>(p)]) continue;
            std::fwrite(row, sizeof(float), static_cast<size_t>(nv), fl);
            std::memcpy(last.data(), row, sizeof(float) * static_cast<size_t>(nv));
        }
        return true;
    };
    for (int p0 = 0; p0 < n; p0 += n_batch) {
        if (!run(p0, std::min(n_batch, n - p0), &toks[static_cast<size_t>(p0)], false)) return 1;
    }
    // greedy continuation: the row of position n-1 picks gen[0]; feeding gen[g] at n+g gives the row picking gen[g+1]
    std::string text;
    for (int g = 0; g < n_gen; g++) {
        int best = 0;
        for (int v = 1; v < nv; v++)
            if (last[static_cast<size_t>(v)] > last[static_cast<size_t>(best)]) best = v;
        if (!forced.empty()) best = forced[static_cast<size_t>(n + g)];
        toks.push_back(best);
        text += piece(vocab, best);
        if (g + 1 == n_gen) break;
        pos.push_back(n + g);
        want.push_back(1);
        if (!run(n + g, 1, &toks[static_cast<size_t>(n + g)], true)) return 1;
    }
    std::fclose(fl);
    if (fn) std::fclose(fn);
    std::ofstream ft(out + ".tokens"), fp(out + ".pos"), fm(out + ".meta"), fg(out + ".gen.txt");
    for (llama_token t : toks) ft << t << "\n";
    for (int p : pos) fp << p << "\n";
    fm << "n_prompt " << n << "\nn_gen " << n_gen << "\nn_vocab " << nv << "\nstride " << stride << "\nbatch " << n_batch
       << "\nubatch " << n_ubatch << "\nkv " << kv << "\nfa " << fa << "\ncpu " << (cpu ? 1 : 0) << "\nforced " << (force.empty() ? 0 : 1) << "\nn_ctx " << cp.n_ctx << "\n";
    fg << text;
    std::fprintf(stderr, "ref_dump: %zu rows of %d, %d prompt + %d generated\n", pos.size(), nv, n, n_gen);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
