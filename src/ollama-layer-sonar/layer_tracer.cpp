// layer_tracer.cpp — "sonar" for LLM execution.
//
// Hooks llama.cpp's eval callback (ggml_backend_sched_eval_callback) and records,
// for every node of the compute graph, during prefill and each decode step:
//   - tensor name (e.g. "attn_norm-12") and the transformer layer it belongs to
//   - ggml op (MUL_MAT, RMS_NORM, SOFT_MAX, ...) and dtype / shape
//   - which backend buffer it lives in (CPU, CUDA0, Metal, Vulkan0, ...)
//   - when it ran and how long it took (on "measured" nodes)
//
// Works on Ollama's model blobs directly: they are plain GGUF files.
//
// Modes (--mode):
//   layer : sync only at the end of every layer (l_out-N) and at the logits.
//           Every node is still logged with its device; durations are per layer.
//           Low overhead -> timings close to real.            (default)
//   node  : sync after EVERY node -> per-node duration, exact ordering.
//           Heavy observer effect (like active sonar revealing the sub):
//           use it for ordering/placement, not absolute speed.
//
// Usage:
//   layer_tracer -m model.gguf -o trace.csv [--ngl N|0.5|-1] [-n 16]
//                [-p "prompt"] [--mode layer|node] [--label name] [-c 2048]
//
// Outputs: trace.csv (one row per graph node per pass) + trace.json (run summary).

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// ---------------------------------------------------------------- trace state

struct Row {
    std::string phase;   // prefill | decode
    int         step;    // 0 for prefill, 1..n for decode tokens
    int         n_tok;   // tokens in this pass
    int         node;    // node index within this pass (execution order)
    int         chunk;   // sync-chunk id within this pass
    std::string name;
    int         layer;   // -1 = not part of a numbered block (embeddings, output, ...)
    std::string op;
    std::string type;
    std::string backend;
    int64_t     ne[4];
    double      t_us;    // time since pass start at which the node was issued
    double      dur_us;  // < 0 if not measured
    bool        measured;
};

struct Tracer {
    bool node_mode = false;
    using clk = std::chrono::steady_clock;

    // per-pass state
    std::string phase = "load";
    int  step = 0, n_tok = 0, node = 0, chunk = 0;
    clk::time_point pass_start;
    clk::time_point chunk_start;
    bool chunk_open = false;
    size_t chunk_first_row = 0;

    std::vector<Row> rows;

    void begin_pass(const char * ph, int st, int nt) {
        phase = ph; step = st; n_tok = nt; node = 0; chunk = 0;
        chunk_open = false;
        pass_start = clk::now();
    }
    double since(clk::time_point a, clk::time_point b) const {
        return std::chrono::duration<double, std::micro>(b - a).count();
    }
};

// "attn_norm-12" -> 12, "Kcur-3 (view)" -> 3, "result_output" -> -1
static int parse_layer(const char * name) {
    const char * dash = nullptr;
    for (const char * p = name; *p; ++p) {
        if (*p == '-' && p[1] >= '0' && p[1] <= '9') {
            const char * q = p + 1;
            while (*q >= '0' && *q <= '9') ++q;
            if (*q == '\0' || *q == ' ') dash = p;   // keep the last match
        }
    }
    if (dash) return atoi(dash + 1);
    // KV-cache views: "cache_k_l5 (view)" -> 5
    if (strncmp(name, "cache_k_l", 9) == 0 || strncmp(name, "cache_v_l", 9) == 0) {
        if (name[9] >= '0' && name[9] <= '9') return atoi(name + 9);
    }
    return -1;
}

static bool is_layer_boundary(const char * name) {
    return (strncmp(name, "l_out-", 6) == 0 && parse_layer(name) >= 0) ||
           strcmp(name, "result_output") == 0;
}

static const char * backend_of(const ggml_tensor * t) {
    const ggml_tensor * s = t->view_src ? t->view_src : t;
    if (s->buffer) return ggml_backend_buffer_name(s->buffer);
    if (t->buffer) return ggml_backend_buffer_name(t->buffer);
    return "none";
}

// Called by ggml_backend_sched for every graph node.
//   ask == true : "do you want this node's result?"  (before compute, no sync)
//   ask == false: node (and everything since the last sync) has been computed + synced
static bool sonar_cb(ggml_tensor * t, bool ask, void * ud) {
    auto * tr = (Tracer *) ud;
    const auto now = Tracer::clk::now();

    if (ask) {
        if (!tr->chunk_open) {
            tr->chunk_open      = true;
            tr->chunk_start     = now;
            tr->chunk_first_row = tr->rows.size();
        }
        Row r;
        r.phase   = tr->phase;
        r.step    = tr->step;
        r.n_tok   = tr->n_tok;
        r.node    = tr->node++;
        r.chunk   = tr->chunk;
        r.name    = t->name;
        r.layer   = parse_layer(t->name);
        r.op      = ggml_op_desc(t);
        r.type    = ggml_type_name(t->type);
        r.backend = backend_of(t);
        for (int i = 0; i < 4; ++i) r.ne[i] = t->ne[i];
        r.t_us     = tr->since(tr->pass_start, now);
        r.dur_us   = -1.0;
        r.measured = false;
        tr->rows.push_back(std::move(r));

        return tr->node_mode || is_layer_boundary(t->name);
    }

    // ask == false: close the chunk; attribute the chunk wall time to its last node
    if (!tr->rows.empty()) {
        Row & last   = tr->rows.back();
        last.dur_us  = tr->since(tr->chunk_start, now);
        last.measured = true;
    }
    tr->chunk_open = false;
    tr->chunk++;
    return true;   // keep computing the graph
}

// ---------------------------------------------------------------- helpers

static void usage(const char * argv0) {
    fprintf(stderr,
        "usage: %s -m model.gguf -o trace.csv [--ngl N|frac|-1] [-n n_gen] [-p prompt]\n"
        "          [--mode layer|node] [--label name] [-c ctx] [-t threads]\n", argv0);
}

static void quiet_log(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
}

static std::string json_escape(const std::string & s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if ((unsigned char) c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += c;
    }
    return o;
}

static std::string csv_field(const std::string & s) {
    if (s.find_first_of(",\"\n") == std::string::npos) return s;
    std::string o = "\"";
    for (char c : s) { if (c == '"') o += '"'; o += c; }
    return o + "\"";
}

// ---------------------------------------------------------------- main

int main(int argc, char ** argv) {
    std::string model_path, out_csv, label, ngl_arg = "-1", mode = "layer";
    std::string prompt = "Explain how a submarine uses sonar to track a ship, in three sentences.";
    int n_gen = 16, n_ctx = 2048, n_threads = 0;
    bool verbose = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { usage(argv[0]); exit(1); }
            return argv[++i];
        };
        if      (a == "-m")                     model_path = next();
        else if (a == "-o")                     out_csv    = next();
        else if (a == "-p")                     prompt     = next();
        else if (a == "-n")                     n_gen      = atoi(next().c_str());
        else if (a == "-c")                     n_ctx      = atoi(next().c_str());
        else if (a == "-t")                     n_threads  = atoi(next().c_str());
        else if (a == "--ngl" || a == "-ngl")   ngl_arg    = next();
        else if (a == "--mode")                 mode       = next();
        else if (a == "--label")                label      = next();
        else if (a == "-v")                     verbose    = true;
        else { usage(argv[0]); return 1; }
    }
    if (model_path.empty() || out_csv.empty() || (mode != "layer" && mode != "node")) {
        usage(argv[0]); return 1;
    }
    if (label.empty()) label = model_path;

    if (!verbose) llama_log_set(quiet_log, nullptr);
    ggml_backend_load_all();
    llama_backend_init();

    // --- resolve --ngl (fractions need n_layer: read metadata with a vocab-only load)
    int ngl;
    if (ngl_arg.find('.') != std::string::npos) {
        llama_model_params vp = llama_model_default_params();
        vp.vocab_only = true;
        llama_model * meta = llama_model_load_from_file(model_path.c_str(), vp);
        if (!meta) { fprintf(stderr, "failed to read metadata: %s\n", model_path.c_str()); return 1; }
        const int nl = llama_model_n_layer(meta);
        llama_model_free(meta);
        ngl = (int) (atof(ngl_arg.c_str()) * nl + 0.5);
    } else {
        ngl = atoi(ngl_arg.c_str());
        if (ngl < 0) ngl = 999;   // offload everything
    }

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    if (!verbose) mp.progress_callback = [](float, void *) { return true; };   // no "...." dots
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "failed to load model: %s\n", model_path.c_str()); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    // --- tokenize
    const int n_prompt = -llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), nullptr, 0, true, true);
    std::vector<llama_token> toks(n_prompt);
    if (llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), toks.data(), n_prompt, true, true) < 0) {
        fprintf(stderr, "tokenize failed\n"); return 1;
    }

    Tracer tr;
    tr.node_mode = (mode == "node");

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx             = std::max(n_ctx, n_prompt + n_gen + 8);
    cp.n_batch           = std::max(n_prompt, 32);
    cp.n_ubatch          = cp.n_batch;
    cp.no_perf           = false;
    cp.cb_eval           = sonar_cb;
    cp.cb_eval_user_data = &tr;
    if (n_threads > 0) { cp.n_threads = n_threads; cp.n_threads_batch = n_threads; }

    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "failed to create context\n"); return 1; }

    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    char desc[256];
    llama_model_desc(model, desc, sizeof desc);
    const int n_layer = llama_model_n_layer(model);
    fprintf(stderr, "[sonar] %s | %s | layers=%d ngl=%d mode=%s prompt_tokens=%d gen=%d\n",
            label.c_str(), desc, n_layer, ngl, mode.c_str(), n_prompt, n_gen);

    // The legacy batch API is deprecated in newest llama.cpp but present in every
    // version from 2025 on, so this file builds against old and new checkouts alike.
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
    using clk = std::chrono::steady_clock;
    std::vector<double> pass_ms;
    std::string generated;

    // --- prefill
    tr.begin_pass("prefill", 0, n_prompt);
    auto t0 = clk::now();
    if (llama_decode(ctx, llama_batch_get_one(toks.data(), n_prompt))) {
        fprintf(stderr, "prefill failed\n"); return 1;
    }
    pass_ms.push_back(std::chrono::duration<double, std::milli>(clk::now() - t0).count());

    // --- decode
    int produced = 0;
    for (int s = 1; s <= n_gen; ++s) {
        llama_token tok = llama_sampler_sample(smpl, ctx, -1);
        if (llama_vocab_is_eog(vocab, tok)) break;
        char piece[128];
        int np = llama_token_to_piece(vocab, tok, piece, sizeof piece, 0, true);
        if (np > 0) generated.append(piece, np);

        tr.begin_pass("decode", s, 1);
        t0 = clk::now();
        if (llama_decode(ctx, llama_batch_get_one(&tok, 1))) {
            fprintf(stderr, "decode failed at step %d\n", s); break;
        }
        pass_ms.push_back(std::chrono::duration<double, std::milli>(clk::now() - t0).count());
        produced++;
    }
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

    // --- write CSV
    FILE * f = fopen(out_csv.c_str(), "w");
    if (!f) { fprintf(stderr, "cannot write %s\n", out_csv.c_str()); return 1; }
    fprintf(f, "label,ngl,mode,phase,step,n_tok,node,chunk,name,layer,op,type,backend,ne0,ne1,ne2,ne3,t_us,dur_us,measured\n");
    for (const Row & r : tr.rows) {
        if (r.phase == "load") continue;   // graph reservation / warm-up passes
        fprintf(f, "%s,%d,%s,%s,%d,%d,%d,%d,%s,%d,%s,%s,%s,%lld,%lld,%lld,%lld,%.2f,",
                csv_field(label).c_str(), ngl, mode.c_str(), r.phase.c_str(), r.step, r.n_tok,
                r.node, r.chunk, csv_field(r.name).c_str(), r.layer, r.op.c_str(), r.type.c_str(),
                csv_field(r.backend).c_str(),
                (long long) r.ne[0], (long long) r.ne[1], (long long) r.ne[2], (long long) r.ne[3], r.t_us);
        if (r.measured) fprintf(f, "%.2f,1\n", r.dur_us); else fprintf(f, ",0\n");
    }
    fclose(f);

    // --- write JSON summary
    std::string out_json = out_csv;
    if (out_json.size() > 4 && out_json.substr(out_json.size() - 4) == ".csv") out_json.resize(out_json.size() - 4);
    out_json += ".json";
    double decode_ms = 0; for (size_t i = 1; i < pass_ms.size(); ++i) decode_ms += pass_ms[i];
    FILE * j = fopen(out_json.c_str(), "w");
    if (j) {
        fprintf(j, "{\n  \"label\": \"%s\",\n  \"model_path\": \"%s\",\n  \"desc\": \"%s\",\n",
                json_escape(label).c_str(), json_escape(model_path).c_str(), json_escape(desc).c_str());
        fprintf(j, "  \"n_layer\": %d,\n  \"n_params\": %llu,\n  \"size_bytes\": %llu,\n",
                n_layer, (unsigned long long) llama_model_n_params(model), (unsigned long long) llama_model_size(model));
        fprintf(j, "  \"ngl_requested\": \"%s\",\n  \"ngl\": %d,\n  \"mode\": \"%s\",\n",
                json_escape(ngl_arg).c_str(), ngl, mode.c_str());
        fprintf(j, "  \"n_prompt\": %d,\n  \"n_decoded\": %d,\n", n_prompt, produced);
        fprintf(j, "  \"prefill_ms\": %.3f,\n  \"decode_ms_total\": %.3f,\n  \"decode_ms_per_token\": %.3f,\n",
                pass_ms.empty() ? 0.0 : pass_ms[0], decode_ms, produced ? decode_ms / produced : 0.0);
        fprintf(j, "  \"pass_ms\": [");
        for (size_t i = 0; i < pass_ms.size(); ++i) fprintf(j, "%s%.3f", i ? ", " : "", pass_ms[i]);
        fprintf(j, "],\n  \"generated\": \"%s\"\n}\n", json_escape(generated).c_str());
        fclose(j);
    }

    fprintf(stderr, "[sonar] prefill %.1f ms | decode %.2f ms/token | %zu node events -> %s\n",
            pass_ms.empty() ? 0.0 : pass_ms[0], produced ? decode_ms / produced : 0.0,
            tr.rows.size(), out_csv.c_str());

    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
