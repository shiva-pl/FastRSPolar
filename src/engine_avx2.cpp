// ISA translation unit: avx2. Compiled with ISA-specific flags (see CMakeLists.txt).
#define PRS_USE_AVX2
#define PRS_ISA_NS prs_avx2
#include "engine.hpp"

namespace prs {
void run_avx2(const Problem& P) { PRS_ISA_NS::run(P); }
void sincos_avx2(const double* x, double* s, double* c, int n) { PRS_ISA_NS::sincos_n(x, s, c, n); }
}
