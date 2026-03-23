#include <cassert>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <exception>
#include <stdexcept>
#include <cmath>
#include "../dense_mat_chol.hpp"

int main () {

    // square matrix multiplication
    auto smm = [](const size_t n, const bool t1, const bool t2, const std::vector<double>& matrix1, const std::vector<double>& matrix2) {
        const size_t s1a = ( t1 ? n : 1 );
        const size_t s1b = ( t1 ? 1 : n );
        const size_t s2a = ( t2 ? n : 1 );
        const size_t s2b = ( t2 ? 1 : n );
        assert(matrix1.size() == n*n);
        assert(matrix2.size() == n*n);
        std::vector<double> result(n*n, 0.0);
        for (size_t j = 0; j < n; j++) {
            for (size_t i = 0; i < n; i++) {
                for (size_t k = 0; k < n; k++) {
                    result[i + n * j] += matrix1[s1a * i + s1b * k] * matrix2[s2a * k + s2b * j];
                }
            }
        }
        return result;
    };

    std::vector<size_t> pivots;
    std::vector<double> lic;
    double tol = 2.0e-3;
    size_t ncf = 0;

    // 1st test: one of the eigenvalues is small enough
    // that only 3 pivots are needed.
    std::vector<double> m1{
        2.20, 1.60, 1.40, 1.55,
        1.60, 2.70, 1.50, 1.40,
        1.40, 1.50, 2.10, 1.85,
        1.55, 1.40, 1.85, 1.713
    };
    std::vector<double> m2(m1);
    ncf = sgchol::dense_matrix_cholesky(4, m2, pivots, lic, tol);
    assert( ncf == 3 );
    m2 = smm(4, false,  true, m2, m2);
    std::cout << "\nRebuilt matrix:" << std::endl;
    for (size_t i = 0; i < 4; i++) {
        for (size_t j = 0; j < 4; j++)
            std::cout << std::setw(12) << std::setprecision(8) << std::scientific << m2.at(i + 4 * j) << " ";
        std::cout << std::endl;
    }
    for (size_t i = 0; i < m1.size(); i++) {
        assert( std::abs(m1.at(i) - m2.at(i)) <= tol);
    }
    std::cout << "\nTest 1 passed!" << std::endl;

    // 2nd test: the eigenvalues are all large enough
    // that all 4 pivots are needed.
    m1.back() = 2.5;
    m2 = m1;
    ncf = sgchol::dense_matrix_cholesky(4, m2, pivots, lic, tol);
    assert( ncf == 4 );
    m2 = smm(4, false,  true, m2, m2);
    std::cout << "\nRebuilt matrix:" << std::endl;
    for (size_t i = 0; i < 4; i++) {
        for (size_t j = 0; j < 4; j++)
            std::cout << std::setw(12) << std::setprecision(8) << std::scientific << m2.at(i + 4 * j) << " ";
        std::cout << std::endl;
    }
    for (size_t i = 0; i < m1.size(); i++) {
        assert( std::abs(m1.at(i) - m2.at(i)) <= tol);
    }
    std::cout << "\nTest 2 passed!" << std::endl;

    // 3rd test: another one for good measure
    tol = 1.0e-12;
    std::vector<double> evecs, evals;
    evecs = std::vector<double>{ 0.5,  0.5,  0.5,  0.5,
                                 0.5,  0.5, -0.5, -0.5,
                                 0.5, -0.5, -0.5,  0.5,
                                 0.5, -0.5,  0.5, -0.5 };
    evals = std::vector<double>{ 7.0, 0.0   , 0.0, 0.0,
                                 0.0, 1.1e-8, 0.0, 0.0,
                                 0.0, 0.0   , 0.5, 0.0,
                                 0.0, 0.0   , 0.0, 4.3e-4 };
    m2 = smm(4, false,  true, evals, evecs);
    m1 = smm(4, false, false, evecs,    m2);
    m2 = m1;
    std::cout << "\nThe matrix:" << std::endl;
    for (size_t i = 0; i < 4; i++) {
        for (size_t j = 0; j < 4; j++)
            std::cout << std::setw(12) << std::setprecision(8) << std::scientific << m2.at(i + 4 * j) << " ";
        std::cout << std::endl;
    }
    ncf = sgchol::dense_matrix_cholesky(4, m2, pivots, lic, tol);
    assert( ncf == 4 );
    std::cout << "\nCholesky factorization of the matrix:" << std::endl;
    for (size_t i = 0; i < 4; i++) {
        for (size_t j = 0; j < 4; j++)
            std::cout << std::setw(12) << std::setprecision(8) << std::scientific << m2.at(i + 4 * j) << " ";
        std::cout << std::endl;
    }
    m2 = smm(4, false,  true, m2, m2);
    std::cout << "\nRebuilt matrix:" << std::endl;
    for (size_t i = 0; i < 4; i++) {
        for (size_t j = 0; j < 4; j++)
            std::cout << std::setw(12) << std::setprecision(8) << std::scientific << m2.at(i + 4 * j) << " ";
        std::cout << std::endl;
    }
    for (size_t i = 0; i < m1.size(); i++) {
        assert( std::abs(m1.at(i) - m2.at(i)) <= tol);
    }
    std::cout << "\nTest 3 passed!" << std::endl;

    return 0;

}