#ifndef SGCHOLESKY_DENSE_MAT_CHOL_HPP
#define SGCHOLESKY_DENSE_MAT_CHOL_HPP

#include <cstddef>
#include <vector>

namespace sgchol {

size_t dense_matrix_cholesky(const size_t n, std::vector<double> & A, std::vector<size_t> & oci,
                             std::vector<double> & lic, const double tol, const bool reorder_rows = false);

} // end namespace sgchol

#endif