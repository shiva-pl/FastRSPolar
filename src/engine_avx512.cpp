// ISA translation unit: avx512. Compiled with ISA-specific flags (see CMakeLists.txt).
#define PRS_USE_AVX512
#define PRS_ISA_NS prs_avx512
#include "engine.hpp"

namespace prs {
void run_avx512(const Problem& P) { PRS_ISA_NS::run(P); }
void sincos_avx512(const double* x, double* s, double* c, int n) { PRS_ISA_NS::sincos_n(x, s, c, n); }
}
