#ifndef SGCHOLESKY_TILED_CF_JK_BUILD_HPP
#define SGCHOLESKY_TILED_CF_JK_BUILD_HPP

#include <vector>
#include <cstdlib>

namespace sgchol {

void sparse_tiled_coul_J_and_exch_K(const size_t nao, const size_t nocc, const std::vector<double> & mocoeff, double * Jmat, double * Kmat);

} // end namespace sgchol

#endif
