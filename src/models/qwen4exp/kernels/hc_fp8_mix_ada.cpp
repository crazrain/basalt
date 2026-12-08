// src/models/qwen4exp/kernels/hc_fp8_mix_ada.cpp - the Ada main build's hc_fp8_mix: the FP8 mix chain is the
// sm_120a TMA GEMM (hc_fp8_mix.cu), so no E4M3 copy is ever registered.  Every caller falls back when has()
// is false (hc_fused_read_a3b, fused_gr_read_multi) and when read() returns false, which is where the
// 2048-wide shape's hyper-connection mix runs on the plain chain.
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"

namespace basalt::kernels {

void hc_fp8_mix_register(const void*, const std::uint8_t*, const std::uint16_t*) {}
bool hc_fp8_mix_has(const void*) { return false; }
bool hc_fp8_mix_read(const HcFusedArgs&, void*) { return false; }

}  // namespace basalt::kernels
