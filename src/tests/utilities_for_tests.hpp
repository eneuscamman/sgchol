#ifndef SGCHOLESKY_TESTS_UTILITIES_FOR_TESTS_HPP
#define SGCHOLESKY_TESTS_UTILITIES_FOR_TESTS_HPP

#include <vector>
#include <string>
#include <fstream>
#include <cassert>

/**
 * @file utilities_for_tests.hpp
 * @brief Contains utility functions for sgchol tests.
 */

namespace sgchol {

namespace tests {

    /**
     * @brief Rebuilds dense two-electron integrals using the provided cholesky factors.
     * 
     * Assumes that the cholesky factors were computed using the sgchol::simple_chol function.
     * 
     * @param cf The cholesky factors.
     * @param m The number of atomic orbitals.
     * @param nfac The number of cholesky factors.
     * @return A vector containing the rebuilt two-electron integrals.
     */
    std::vector<double> rebuild_two_electron_integrals_simple(const std::vector<double> & cf, const size_t m, const size_t nfac) {
        std::vector<double> ints(m*m*m*m, 0.0);
        for (size_t i = 0; i < nfac; i++)
            for (size_t s = 0; s < m; s++)
                for (size_t r = 0; r < m; r++)
                    for (size_t q = 0; q < m; q++)
                        for (size_t p = 0; p < m; p++)
                            ints.at(p + m*q + m*m*r + m*m*m*s) += cf.at(m*m*i + p + m*q) * cf.at(m*m*i + r + m*s);
        return ints;
    }

    /**
     * @brief Reads a matrix from a text file in column-major order.
     */
    std::vector<double> read_matrix(const std::string & filename, size_t nrows, size_t ncols) {
        std::ifstream file(filename);
        assert(file.is_open());
        std::vector<double> matrix(nrows * ncols);
        for (size_t i = 0; i < nrows; ++i) {
            for (size_t j = 0; j < ncols; ++j) {
                assert(file >> matrix.at(i + j * nrows));
            }
        }
        return matrix;
    }

} // end namespace tests

} // end namespace sgchol

#endif