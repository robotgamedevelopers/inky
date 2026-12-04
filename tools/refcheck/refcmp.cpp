// Compare two dumps of the same rows (scripts/refcheck.sh): A is the reference, B the candidate.
//   refcmp REF_PREFIX A.logits B.logits LABEL [rows.tsv]
// REF_PREFIX.{tokens,pos,meta} name the rows (written by ref_dump). Per row: KL(A||B) in nats over the full
// vocabulary, top-1 agreement, A's top-1 margin, and each side's NLL of the token that actually comes next (on prompt
// rows that is the real text, so pf_nll_* says which side models the text better). Prints one summary line of key=value pairs; rows.tsv gets every row.
// The greedy match is the number of leading continuation rows where argmax(B) is A's greedy token, i.e. how many
// tokens B's own greedy decoding would reproduce before it first departs.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static std::vector<long> read_nums(const std::string & path) {
    std::ifstream f(path);
    std::vector<long> v;
    long x;
    while (f >> x) v.push_back(x);
    return v;
}

static long meta(const std::string & prefix, const std::string & key) {
    std::ifstream f(prefix + ".meta");
    std::string k;
    std::string v;
    while (f >> k >> v)
        if (k == key) return std::atol(v.c_str());
    std::fprintf(stderr, "refcmp: %s.meta has no %s\n", prefix.c_str(), key.c_str());
    std::exit(2);
}

struct Row {
    long pos;
    bool decode;
    double kl, margin_a, dlp, nll_a, nll_b;
    int top_a, top_b;
    long next;
};

static double pct(std::vector<double> v, double q) {
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    double idx = q * static_cast<double>(v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx)), hi = static_cast<size_t>(std::ceil(idx));
    return v[lo] + (v[hi] - v[lo]) * (idx - static_cast<double>(lo));
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: refcmp REF_PREFIX A.logits B.logits LABEL [rows.tsv]\n");
        return 2;
    }
    std::string ref = argv[1];
    const long nv = meta(ref, "n_vocab"), n_prompt = meta(ref, "n_prompt");
    std::vector<long> toks = read_nums(ref + ".tokens"), pos = read_nums(ref + ".pos");
    std::ifstream fa(argv[2], std::ios::binary), fb(argv[3], std::ios::binary);
    if (!fa || !fb) {
        std::fprintf(stderr, "refcmp: cannot open %s or %s\n", argv[2], argv[3]);
        return 2;
    }
    std::vector<float> a(static_cast<size_t>(nv)), b(static_cast<size_t>(nv));
    std::vector<Row> rows;
    for (long p : pos) {
        if (!fa.read(reinterpret_cast<char *>(a.data()), nv * 4) || !fb.read(reinterpret_cast<char *>(b.data()), nv * 4)) {
            std::fprintf(stderr, "refcmp: short logits file at position %ld\n", p);
            return 2;
        }
        double ma = -INFINITY, mb = -INFINITY;
        int ta = 0, tb = 0;
        for (long v = 0; v < nv; v++) {
            if (!std::isfinite(a[v]) || !std::isfinite(b[v])) {
                std::fprintf(stderr, "refcmp: non-finite logit at position %ld token %ld\n", p, v);
                return 2;
            }
            if (a[v] > ma) { ma = a[v]; ta = static_cast<int>(v); }
            if (b[v] > mb) { mb = b[v]; tb = static_cast<int>(v); }
        }
        double sa = 0, sb = 0, second = -INFINITY;
        for (long v = 0; v < nv; v++) {
            sa += std::exp(a[v] - ma);
            sb += std::exp(b[v] - mb);
            if (v != ta && a[v] > second) second = a[v];
        }
        double la = ma + std::log(sa), lb = mb + std::log(sb), kl = 0;
        for (long v = 0; v < nv; v++) {
            double lpa = a[v] - la, lpb = b[v] - lb;
            kl += std::exp(lpa) * (lpa - lpb);
        }
        long next = p + 1 < static_cast<long>(toks.size()) ? toks[static_cast<size_t>(p + 1)] : -1;
        double dlp = (b[ta] - lb) - (a[ta] - la);
        double nll_a = next >= 0 ? la - a[next] : NAN, nll_b = next >= 0 ? lb - b[next] : NAN;
        rows.push_back({p, p >= n_prompt, std::max(kl, 0.0), ma - second, dlp, nll_a, nll_b, ta, tb, next});
    }
    auto summary = [&](bool want_decode, const char * name) {
        std::vector<double> kls;
        long agree = 0, cnt = 0, worst_pos = -1;
        double worst = -1;
        for (auto & r : rows) {
            if (r.decode != want_decode) continue;
            kls.push_back(r.kl);
            cnt++;
            agree += r.top_a == r.top_b;
            if (r.kl > worst) { worst = r.kl; worst_pos = r.pos; }
        }
        double mean = 0, na = 0, nb = 0;
        for (double k : kls) mean += k;
        mean = cnt ? mean / static_cast<double>(cnt) : NAN;
        for (auto & r : rows)
            if (r.decode == want_decode) { na += r.nll_a; nb += r.nll_b; }
        if (!want_decode) std::printf(" pf_nll_ref=%.4f pf_nll_cand=%.4f", na / static_cast<double>(cnt), nb / static_cast<double>(cnt));
        std::printf(" %s_rows=%ld %s_kl_mean=%.3g %s_kl_p50=%.3g %s_kl_p99=%.3g %s_kl_p999=%.3g %s_kl_max=%.3g@%ld %s_top1=%ld/%ld",
                    name, cnt, name, mean, name, pct(kls, 0.5), name, pct(kls, 0.99), name, pct(kls, 0.999), name, worst,
                    worst_pos, name, agree, cnt);
    };
    std::vector<double> all;
    long agree = 0, greedy = 0, first_flip = -1;
    double flip_margin = NAN;
    bool still = true;
    for (auto & r : rows) {
        all.push_back(r.kl);
        agree += r.top_a == r.top_b;
        if (r.pos >= n_prompt - 1 && still) {
            // rows from the last prompt position on picked the continuation
            if (r.top_b == r.next) greedy++;
            else { still = false; first_flip = r.pos; flip_margin = r.margin_a; }
        }
    }
    double mean = 0;
    for (double k : all) mean += k;
    mean /= static_cast<double>(all.size());
    std::printf("%s rows=%zu kl_mean=%.3g kl_p99=%.3g kl_p999=%.3g kl_max=%.3g top1=%ld/%zu greedy_match=%ld/%ld", argv[4],
                rows.size(), mean, pct(all, 0.99), pct(all, 0.999), *std::max_element(all.begin(), all.end()), agree,
                rows.size(), greedy, meta(ref, "n_gen"));
    if (first_flip >= 0) std::printf(" first_departure=%ld(ref_margin=%.3f)", first_flip, flip_margin);
    summary(false, "pf");
    summary(true, "dec");
    std::printf("\n");
    if (argc > 5) {
        std::FILE * f = std::fopen(argv[5], "w");
        std::fprintf(f, "pos\tkind\tkl\ttop_ref\ttop_cand\tref_margin\tdlogp_ref_top\tnext\tnll_ref\tnll_cand\n");
        for (auto & r : rows)
            std::fprintf(f, "%ld\t%s\t%.6g\t%d\t%d\t%.4f\t%.5f\t%ld\t%.4f\t%.4f\n", r.pos, r.decode ? "dec" : "pf", r.kl,
                         r.top_a, r.top_b, r.margin_a, r.dlp, r.next, r.nll_a, r.nll_b);
        std::fclose(f);
    }
    return 0;
}
