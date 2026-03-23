#include <cassert>
#include "int_engine_test.hpp"
#include "utilities_for_tests.hpp"
#include "../simple_cholesky.hpp"

int main(int argc, char ** argv) {

    assert(argc == 2);

    // Prepare the test integral engine by reading in the two-electron integrals
    // from the file provided as the first command-line argument.
    sgchol::tests::IntEngineTest ie(argv[1]);

    // evaluate the cholesky decomposition
    const double tol = 1.0e-6;
    const bool verbose = true;
    std::vector<double> cf; // will be the cholesky factors
    const size_t nfac = sgchol::simple_chol(&ie, cf, tol, verbose);

    // re-build the two-electron integrals from the cholesky factors
    auto dense_integrals = sgchol::tests::rebuild_two_electron_integrals_simple(cf, ie.nao(), nfac);
    //const size_t m = ie.nao(); // number of atomic orbitals
    //std::vector<double> dense_integrals(m*m*m*m, 0.0);
    //for (size_t i = 0; i < nfac; i++)
    //  for (size_t s = 0; s < m; s++)
    //    for (size_t r = 0; r < m; r++)
    //      for (size_t q = 0; q < m; q++)
    //        for (size_t p = 0; p < m; p++)
    //          dense_integrals.at(p + m*q + m*m*r + m*m*m*s) += cf.at(m*m*i + p + m*q) * cf.at(m*m*i + r + m*s);

    ie.verify_two_electron_integrals(dense_integrals, tol);
    std::cout << "Test of simple_chol passed!" << std::endl;

    return 0;

}