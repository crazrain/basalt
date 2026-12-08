// src/kernels/cuda/moe_tile_ada.cpp - the Ada main build's moe_ffn tiles. The pipelined products are the TMA
// kernels (expert_tma.cuh, sm_90+); they serve the verifier's window recorder, which Ada runs without.
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/log.hpp"

#include <cstdlib>

namespace basalt::kernels::moe {

namespace {
[[noreturn]] void refuse() {
    basalt::log::error("basalt", "the MoE tile products need TMA (sm_90+); this build targets Ada");
    std::exit(1);
}
}  // namespace

void gate_up_tile(const Experts&, const TilePlan&, const float*, int, uint16_t*, uint16_t*, void*) { refuse(); }
void down_tile(const Experts&, const TilePlan&, const uint16_t*, float*, void*) { refuse(); }

}  // namespace basalt::kernels::moe
