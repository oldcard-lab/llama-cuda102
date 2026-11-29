// Single-column matvec and D2D microbenchmark. See docs/DECODE-MATVEC.md.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// ---- bench layout constants ----
static const int N_GROUPS        = 9;                          // stacked groups, sync at every boundary
static const int GRAPHS_PER_GRP  = 50;                         // ggml graph calls per group
static const int GRAPH_WARMUP    = 50;                         // untimed warmup graph calls first
static const int COPIES_PER_GRP  = 8;                          // cudaMemcpy D2D copies per group
static const int COPY_WARMUP     = 8;                          // untimed warmup copies first
static const size_t D2D_BYTES    = (size_t) 32 * 1024 * 1024; // 32 MiB = 33554432 bytes

static const double PER_ROW_LIMIT = 2e-5;   // Kepler (mmvk): worst per-row scaled error
static const double NMSE_LIMIT    = 5e-4;   // stock (MMV=0): normalized squared error

static double us_since(const std::chrono::steady_clock::time_point & t0) {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

static double median_n(const double * v, int n) {
    std::vector<double> s(v, v + n);
    std::sort(s.begin(), s.end());
    return n & 1 ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
}

static bool stock_mode() {
    const char *value = std::getenv("GGML_CUDA_KEPLER_MMV");
    return value && !std::strcmp(value, "0");
}

// ---- JSON helpers ----
static std::string jesc(const char * s) {
    std::string o;
    for (const unsigned char * p = (const unsigned char *) s; *p; ++p) {
        switch (*p) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n";  break;
            case '\r': o += "\\r";  break;
            case '\t': o += "\\t";  break;
            default:
                if (*p < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", (unsigned) *p); o += b; }
                else o += (char) *p;
        }
    }
    return o;
}

static std::string jarr(const double * v, int n, const char * fmt) {
    std::string o = "[";
    for (int i = 0; i < n; ++i) {
        char b[64];
        snprintf(b, sizeof b, fmt, v[i]);
        if (i) o += ',';
        o += b;
    }
    return o + "]";
}

// ---- CUDA error tracking: per-call return codes, plus cudaGetLastError() polls at phase boundaries
// (launch errors from async kernels surface only in the sticky state). Counts are diagnostics; pass
// requires zero.
struct cuda_errs {
    int count = 0;
    std::string first;
    void add(cudaError_t e) {
        if (e == cudaSuccess) return;
        if (count == 0) first = cudaGetErrorString(e);
        ++count;
    }
    void poll() { add(cudaGetLastError()); }
};

// ---- results ----
struct case_res {
    size_t packed_bytes = 0;
    double worst_row_rel = 0.0, nmse = 0.0;           // poisoned correctness runs
    double timed_worst_row_rel = 0.0, timed_nmse = 0.0;
    int64_t nonfinite = 0, first_nonfinite_row = -1, timed_nonfinite = 0;
    bool repeat_identical = false, timed_identical = false;
    double graph_us[N_GROUPS] = {};
    double us_per_graph_median = 0.0;
    int graph_status_errors = 0;
    std::string fatal;
};

struct d2d_res {
    double us_per_group[N_GROUPS] = {};
    double us_per_copy_median = 0.0, gbps_rw = 0.0;
    bool data_ok = false, ran = false;
};

// The decode case: 2-D weights buffer (K x M) x one F32 column (K x 1) -> out (M x 1). Deterministic
// inputs; fp64 reference from ggml's own dequantization of the packed bytes; poisoned, bitwise-repeated
// correctness runs; then warmup and 9 stacked groups of 50 graph calls with synchronize boundaries; then
// the final timed output is fetched and validated too.
static void run_case(ggml_backend_t be, ggml_type type, int64_t m, int64_t k, case_res & R, cuda_errs & ce) {

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // weights (k x m), quantized with ggml's reference quantizer
    std::vector<float> wf((size_t) k * (size_t) m), yf((size_t) k);
    for (size_t i = 0; i < wf.size(); ++i) wf[i] = nd(rng);
    for (size_t i = 0; i < yf.size(); ++i) yf[i] = nd(rng);
    const size_t row_sz = ggml_row_size(type, k);
    std::vector<uint8_t> wq(row_sz * (size_t) m);
    ggml_quantize_chunk(type, wf.data(), wq.data(), 0, m, k, nullptr);
    if (type == GGML_TYPE_Q8_0) {
        // uniform int8 quants, -128 and +127 included (the quantizer never emits -128): every byte
        // lane sees both sign boundaries; d stays the quantizer's (kept from mmvk-check)
        std::uniform_int_distribution<int> bd(-128, 127);
        const size_t bs = ggml_type_size(type);
        for (size_t b = 0; b < wq.size() / bs; ++b)
            for (size_t j = 2; j < bs; ++j) wq[b * bs + j] = (uint8_t) (int8_t) bd(rng);
    }
    R.packed_bytes = row_sz * (size_t) m;   // exact packed weights bytes (== ggml_nbytes of A)
    // fp64 reference from ggml's own dequantization of the quantized bytes
    const auto * tt = ggml_get_type_traits(type);
    std::vector<float> wd((size_t) k);
    std::vector<double> ref((size_t) m), mag((size_t) m);
    for (int64_t r = 0; r < m; ++r) {
        tt->to_float(wq.data() + (size_t) r * row_sz, wd.data(), k);
        double acc = 0.0, amag = 0.0;
        for (int64_t j = 0; j < k; ++j) {
            const double p = (double) wd[j] * (double) yf[j];
            acc += p; amag += std::fabs(p);
        }
        ref[r] = acc; mag[r] = amag;
    }
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) { R.fatal = "ggml_init failed"; return; }
    ggml_tensor * A = ggml_new_tensor_2d(ctx, type, k, m);          // weights (K x M)
    ggml_tensor * Y = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1); // one token (K x 1)
    ggml_tensor * O = ggml_mul_mat(ctx, A, Y);                      // out (M x 1)
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, O);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        R.fatal = "ggml_backend_alloc_ctx_tensors failed";
        ggml_free(ctx);
        return;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);   // weights buffer
    ggml_backend_tensor_set(A, wq.data(), 0, wq.size());
    ggml_backend_tensor_set(Y, yf.data(), 0, yf.size() * sizeof(float));
    // correctness: NaN-poisoned, bitwise-repeated runs
    std::vector<float> nanv((size_t) m, std::nanf("")), out1((size_t) m), out2((size_t) m), out3((size_t) m);
    for (int rep = 0; rep < 2; ++rep) {
        ggml_backend_tensor_set(O, nanv.data(), 0, nanv.size() * sizeof(float));   // poison dst
        if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) ++R.graph_status_errors;
        ggml_backend_tensor_get(O, rep == 0 ? out1.data() : out2.data(), 0, out1.size() * sizeof(float));
        ce.poll();
    }
    double sse = 0.0, denom = 0.0;
    for (int64_t r = 0; r < m; ++r) {
        const double o = out1[r];
        if (!std::isfinite(o)) { ++R.nonfinite; if (R.first_nonfinite_row < 0) R.first_nonfinite_row = r; continue; }
        const double d = o - ref[r];
        sse += d * d; denom += ref[r] * ref[r];
        const double rel = std::fabs(d) / (mag[r] > 0 ? mag[r] : 1.0);
        if (rel > R.worst_row_rel) R.worst_row_rel = rel;
    }
    R.nmse = denom > 0 ? sse / denom : sse;
    R.repeat_identical = std::memcmp(out1.data(), out2.data(), out1.size() * sizeof(float)) == 0;
    // timing: warmup first, then stacked groups of 50 graph calls with synchronize boundaries
    for (int i = 0; i < GRAPH_WARMUP; ++i)
        if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) ++R.graph_status_errors;
    ce.add(cudaDeviceSynchronize());
    ce.poll();
    for (int g = 0; g < N_GROUPS; ++g) {
        const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < GRAPHS_PER_GRP; ++i)
            if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { ++R.graph_status_errors; break; }
        ce.add(cudaDeviceSynchronize());   // the group boundary
        R.graph_us[g] = us_since(t0);
        ce.poll();
    }
    R.us_per_graph_median = median_n(R.graph_us, N_GROUPS) / GRAPHS_PER_GRP;
    // validate the final timed output too: finite, error-checked, bitwise-equal to the first run
    ggml_backend_tensor_get(O, out3.data(), 0, out3.size() * sizeof(float));
    ce.poll();
    sse = 0.0; denom = 0.0;
    for (int64_t r = 0; r < m; ++r) {
        const double o = out3[r];
        if (!std::isfinite(o)) { ++R.timed_nonfinite; continue; }
        const double d = o - ref[r];
        sse += d * d; denom += ref[r] * ref[r];
        const double rel = std::fabs(d) / (mag[r] > 0 ? mag[r] : 1.0);
        if (rel > R.timed_worst_row_rel) R.timed_worst_row_rel = rel;
    }
    R.timed_nmse = denom > 0 ? sse / denom : sse;
    R.timed_identical = std::memcmp(out1.data(), out3.data(), out1.size() * sizeof(float)) == 0;
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// Same-device 32 MiB cudaMemcpy D2D: warmup, 9 groups of 8 copies with a synchronize per group, then
// validate that the bytes that landed in the destination match the deterministic source pattern.
static void bench_d2d(d2d_res & D, cuda_errs & ce) {
    uint8_t * da = nullptr, * db = nullptr;
    std::vector<uint8_t> hsrc(D2D_BYTES), hchk(D2D_BYTES);
    uint64_t x = 1234;                        // splitmix64 from a fixed seed: deterministic pattern
    for (size_t i = 0; i < D2D_BYTES; ++i) {
        x += 0x9E3779B97F4A7C15ULL;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D49BB133111EBULL;
        hsrc[i] = (uint8_t) ((z ^ (z >> 31)) >> 56);
    }
    const cudaError_t ea = cudaMalloc(&da, D2D_BYTES);
    const cudaError_t eb = cudaMalloc(&db, D2D_BYTES);
    ce.add(ea); ce.add(eb);
    if (ea != cudaSuccess || eb != cudaSuccess) {
        if (da) cudaFree(da);
        if (db) cudaFree(db);
        return;                               // D.ran stays false -> pass = false
    }
    ce.add(cudaMemcpy(da, hsrc.data(), D2D_BYTES, cudaMemcpyHostToDevice));
    for (int i = 0; i < COPY_WARMUP; ++i)
        ce.add(cudaMemcpy(db, da, D2D_BYTES, cudaMemcpyDeviceToDevice));
    ce.add(cudaDeviceSynchronize());
    for (int g = 0; g < N_GROUPS; ++g) {      // 9 groups of 8, synchronize at each boundary
        const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < COPIES_PER_GRP; ++i)
            ce.add(cudaMemcpy(db, da, D2D_BYTES, cudaMemcpyDeviceToDevice));
        ce.add(cudaDeviceSynchronize());      // the group boundary
        D.us_per_group[g] = us_since(t0);
    }
    D.ran = true;
    D.us_per_copy_median = median_n(D.us_per_group, N_GROUPS) / COPIES_PER_GRP;
    D.gbps_rw = D.us_per_copy_median > 0 ? (2.0 * (double) D2D_BYTES / (D.us_per_copy_median * 1e-6)) / 1e9 : 0.0;
    // validate the data that landed in db against the source pattern
    const cudaError_t ev = cudaMemcpy(hchk.data(), db, D2D_BYTES, cudaMemcpyDeviceToHost);
    ce.add(ev);
    D.data_ok = ev == cudaSuccess && std::memcmp(hsrc.data(), hchk.data(), D2D_BYTES) == 0;
    ce.add(cudaFree(da));
    ce.add(cudaFree(db));
}

// Fatal-path record: still exactly one JSON record, on stdout.
static int fail_json(const std::string & msg) {
    printf("{\"tool\":\"decode-bench\",\"fatal\":\"%s\",\"pass\":false}\n", jesc(msg.c_str()).c_str());
    return 2;
}

int main(int argc, char ** argv) {
    // CLI: decode-bench q4_K|q8_0 M K
    if (argc != 4) {
        fprintf(stderr, "usage: decode-bench q4_K|q8_0 M K   (GGML_CUDA_KEPLER_MMV=0 selects stock limits)\n");
        return fail_json("usage: decode-bench q4_K|q8_0 M K");
    }
    std::string tn(argv[1]);
    for (auto & c : tn) c = (char) std::tolower((unsigned char) c);
    ggml_type type;
    long long blk = 0;
    if (tn == "q4_k")      { type = GGML_TYPE_Q4_K; blk = 256; }
    else if (tn == "q8_0") { type = GGML_TYPE_Q8_0; blk = 32;  }
    else return fail_json("type must be q4_K or q8_0");
    char * e = nullptr;
    const long long m = std::strtoll(argv[2], &e, 10);
    if (e == argv[2] || *e || m < 1) return fail_json("M must be a positive integer");
    e = nullptr;
    const long long k = std::strtoll(argv[3], &e, 10);
    if (e == argv[3] || *e || k < blk || k % blk != 0) {
        char msg[128];
        snprintf(msg, sizeof msg, "K=%lld is not a positive multiple of the %s block (%lld)",
                 k, argv[1], blk);
        return fail_json(msg);
    }
    if ((double) m * (double) k > 1e9) return fail_json("M*K exceeds 1e9 (host fp64 reference cap)");

    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) return fail_json("no CUDA backend (ggml_backend_cuda_init failed)");
    const bool stock = stock_mode();
    cuda_errs ce_graph, ce_d2d;
    case_res R;
    d2d_res D;
    run_case(be, type, m, k, R, ce_graph);
    bench_d2d(D, ce_d2d);

    const bool err_ok   = stock ? R.nmse <= NMSE_LIMIT : R.worst_row_rel <= PER_ROW_LIMIT;
    const bool timed_ok = stock ? R.timed_nmse <= NMSE_LIMIT : R.timed_worst_row_rel <= PER_ROW_LIMIT;
    const bool pass = R.fatal.empty()
        && R.nonfinite == 0 && R.timed_nonfinite == 0
        && R.repeat_identical && R.timed_identical
        && err_ok && timed_ok
        && R.graph_status_errors == 0 && ce_graph.count == 0
        && D.ran && D.data_ok && ce_d2d.count == 0;

    // one JSON record on stdout
    {
        double per_graph[N_GROUPS], per_copy[N_GROUPS];
        for (int g = 0; g < N_GROUPS; ++g) {
            per_graph[g] = R.graph_us[g] / GRAPHS_PER_GRP;
            per_copy[g]  = D.us_per_group[g] / COPIES_PER_GRP;
        }
        char b[128];
        std::string js = "{";
        js += "\"tool\":\"decode-bench\"";
        snprintf(b, sizeof b, ",\"type\":\"%s\"", ggml_type_name(type)); js += b;
        snprintf(b, sizeof b, ",\"m\":%lld,\"k\":%lld,\"n\":1", (long long) m, (long long) k); js += b;
        js += std::string(",\"mode\":\"") + (stock ? "stock" : "kepler") + "\"";
        snprintf(b, sizeof b, ",\"seed\":%d", 1234); js += b;
        snprintf(b, sizeof b, ",\"packed_bytes\":%llu,\"copy_bytes\":%llu",
                 (unsigned long long) R.packed_bytes, (unsigned long long) D2D_BYTES); js += b;
        js += ",\"fatal\":\"" + jesc(R.fatal.c_str()) + "\"";
        // errors
        snprintf(b, sizeof b, ",\"errors\":{\"nonfinite\":%lld,\"first_nonfinite_row\":%lld",
                 (long long) R.nonfinite, (long long) R.first_nonfinite_row); js += b;
        snprintf(b, sizeof b, ",\"worst_row_rel\":%.3e,\"nmse\":%.3e", R.worst_row_rel, R.nmse); js += b;
        snprintf(b, sizeof b, ",\"timed_nonfinite\":%lld,\"timed_worst_row_rel\":%.3e,\"timed_nmse\":%.3e",
                 (long long) R.timed_nonfinite, R.timed_worst_row_rel, R.timed_nmse); js += b;
        snprintf(b, sizeof b, ",\"per_row_limit\":%.1e,\"nmse_limit\":%.1e", PER_ROW_LIMIT, NMSE_LIMIT); js += b;
        snprintf(b, sizeof b, ",\"graph_status_errors\":%d,\"graph_cuda_errors\":%d",
                 R.graph_status_errors, ce_graph.count); js += b;
        js += ",\"graph_cuda_first_err\":\"" + jesc(ce_graph.first.c_str()) + "\"";
        snprintf(b, sizeof b, ",\"d2d_cuda_errors\":%d", ce_d2d.count); js += b;
        js += ",\"d2d_cuda_first_err\":\"" + jesc(ce_d2d.first.c_str()) + "\"";
        js += "}";
        // repeat flags
        snprintf(b, sizeof b, ",\"repeat\":{\"identical\":%s,\"timed_identical\":%s}",
                 R.repeat_identical ? "true" : "false", R.timed_identical ? "true" : "false"); js += b;
        // graph times: microseconds per single graph
        snprintf(b, sizeof b, ",\"graph\":{\"warmup\":%d,\"groups\":%d,\"calls_per_group\":%d",
                 GRAPH_WARMUP, N_GROUPS, GRAPHS_PER_GRP); js += b;
        js += ",\"us_per_group\":" + jarr(R.graph_us, N_GROUPS, "%.3f");
        js += ",\"us_per_graph\":" + jarr(per_graph, N_GROUPS, "%.3f");
        snprintf(b, sizeof b, ",\"us_per_graph_median\":%.3f}", R.us_per_graph_median); js += b;
        // d2d times
        snprintf(b, sizeof b, ",\"d2d\":{\"warmup\":%d,\"groups\":%d,\"copies_per_group\":%d",
                 COPY_WARMUP, N_GROUPS, COPIES_PER_GRP); js += b;
        js += ",\"us_per_group\":" + jarr(D.us_per_group, N_GROUPS, "%.3f");
        js += ",\"us_per_copy\":" + jarr(per_copy, N_GROUPS, "%.3f");
        snprintf(b, sizeof b, ",\"us_per_copy_median\":%.3f,\"gbps_rw\":%.1f,\"data_ok\":%s}",
                 D.us_per_copy_median, D.gbps_rw, D.data_ok ? "true" : "false"); js += b;
        snprintf(b, sizeof b, ",\"pass\":%s}", pass ? "true" : "false"); js += b;
        printf("%s\n", js.c_str());
    }
    ggml_backend_free(be);
    return pass ? 0 : 1;
}
