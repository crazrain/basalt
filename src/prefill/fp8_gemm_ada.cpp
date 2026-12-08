// src/prefill/fp8_gemm_ada.cpp - the Ada main build's prefill FP8 A8 GEMM. The product is the sm_120a
// block-scaled mma (fp8_gemm.cu); Ada has plain e4m3 mma.sync and this port is pending, so a model with FP8
// dense weights is refused here rather than run on a wrong product.
#include "basalt/kernels/fp8_gemm.hpp"
#include "basalt/log.hpp"

#include <cstdlib>

namespace basalt::kernels {

void fp8_a8_gemm_f32(const Fp8A8Gemm&, float*, void*) {
    basalt::log::error("basalt", "the FP8 dense projections need sm_120a (Blackwell); this build targets Ada");
    std::exit(1);
}

}  // namespace basalt::kernels
