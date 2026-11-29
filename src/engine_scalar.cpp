// ISA translation unit: scalar. Compiled with ISA-specific flags (see CMakeLists.txt).

#define PRS_ISA_NS prs_scalar
#include "engine.hpp"

namespace prs {
void run_scalar(const Problem& P) { PRS_ISA_NS::run(P); }
void sincos_scalar(const double* x, double* s, double* c, int n) { PRS_ISA_NS::sincos_n(x, s, c, n); }
}
