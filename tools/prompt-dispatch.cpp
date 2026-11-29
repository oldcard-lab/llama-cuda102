// One deterministic prompt evaluation against the installed v1.0.0 API.
#include "llama.h"
#include "ggml-backend.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char **argv) try {
    if (argc != 6) throw std::runtime_error("usage: prompt-dispatch MODEL cpu|cuda N REPEATS LOGITS");
    const std::string backend = argv[2];
    const int n = std::stoi(argv[3]), repeats = std::stoi(argv[4]);
    if ((backend != "cpu" && backend != "cuda") || n < 2 || n > 64 || repeats < 0)
        throw std::runtime_error("invalid backend, token count, or repetitions");
    const bool gpu = backend == "cuda";
    ggml_backend_load_all();
    llama_backend_init();
    auto device = ggml_backend_dev_by_name("CUDA0");
    if (gpu && !device) throw std::runtime_error("CUDA0 unavailable");
    ggml_backend_dev_t devices[] = {gpu ? device : nullptr, nullptr};
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = gpu ? 99 : 0;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) throw std::runtime_error("model load failed");
    auto cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 64; cp.n_ubatch = 64;
    cp.n_threads = 1; cp.n_threads_batch = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv = gpu; cp.op_offload = gpu;
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx) throw std::runtime_error("context creation failed");
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (vocab < 200) throw std::runtime_error("fixture needs at least 200 tokens");
    std::vector<llama_token> tokens(n);
    for (int i = 0; i < n; ++i) tokens[i] = 100 + i;
    for (int i = 0; i <= repeats; ++i) {
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_synchronize(ctx);
        const auto begin = std::chrono::steady_clock::now();
        if (llama_decode(ctx, llama_batch_get_one(tokens.data(), n))) throw std::runtime_error("decode failed");
        llama_synchronize(ctx);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-begin).count();
        std::printf("sample %d %.6f\n", i, ms);
    }
    const float *logits = llama_get_logits_ith(ctx, -1);
    if (!logits) throw std::runtime_error("missing last-token logits");
    for (int j = 0; j < vocab; ++j) if (!std::isfinite(logits[j])) throw std::runtime_error("nonfinite logit");
    std::ofstream file(argv[5], std::ios::binary);
    file.write(reinterpret_cast<const char *>(logits), vocab * sizeof(float));
    file.close();
    if (!file) throw std::runtime_error("logits write failed");
    if (gpu) {
        size_t free, total;
        ggml_backend_dev_memory(device, &free, &total);
        std::printf("free_bytes %zu total_bytes %zu\n", free, total);
    }
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
} catch (const std::exception &ex) {
    std::fprintf(stderr, "%s\n", ex.what());
    return 1;
}
