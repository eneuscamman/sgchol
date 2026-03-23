#ifndef SGCHOLESKY_SIMPLE_CHOLESKY_HPP
#define SGCHOLESKY_SIMPLE_CHOLESKY_HPP

#include "int_engine_base.hpp"

namespace sgchol {

    size_t simple_chol(sgchol::IntEngineBase * engine, std::vector<double> & chol_factors, const double tol, const bool verbose = false,
                       const std::vector<size_t> & pivots = std::vector<size_t>());

}

#endif