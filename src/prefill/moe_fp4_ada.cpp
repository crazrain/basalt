// src/prefill/moe_fp4_ada.cpp - the Ada main build's prefill::fp4. The FP4 fused prompt experts are the sm_120a
// TMA GEMM (moe_fp4.cu); Ada routes every expert group away from it (tma_fits is false, which is what the
// callers branch on) and refuses the products that would need it. The layout arithmetic is the file's own
// (pure sizes, no instructions), so the shared layout code links unchanged.
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/log.hpp"

#include <cstdio>
#include <cstdlib>

namespace basalt::prefill::fp4 {

namespace {
[[noreturn]] void refuse() {
    basalt::log::error("basalt", "the FP4 fused prompt experts need sm_120a (Blackwell); this build targets Ada");
    std::exit(1);
}
constexpr int kKTile = 128, kTile = kTileTokens, kAStage = kTile * kKTile / 2 + kTile * kKTile / 16;
}  // namespace

bool tma_fits(int, int) { return false; }

size_t a4_bytes(int64_t rows, int64_t cols, int experts) {
    return (size_t) ((rows + kTile - 1) / kTile + experts) * (size_t) ((cols + kKTile - 1) / kKTile) * kAStage;
}
size_t scale_count(int64_t rows, int experts) {
    return (size_t) ((rows + kTile - 1) / kTile + experts) * kTile;
}
size_t token_bytes(int64_t tokens, int64_t cols) { return (size_t) tokens * (size_t) (cols / 2 + cols / 16); }

void plan_blocks(const int32_t*, int, int32_t*, int32_t*, void*, int32_t*) { refuse(); }
void quantize_tokens(const float*, int64_t, int64_t, int64_t, void*, float*, void*, bool) { refuse(); }
void quantize_tokens_f16(const uint16_t*, int64_t, int64_t, int64_t, void*, float*, void*) { refuse(); }
int run_group(const Group&, int64_t, void*) { refuse(); }
void run_batch(const Batch&, void*) { refuse(); }
void warm() {}

}  // namespace basalt::prefill::fp4
