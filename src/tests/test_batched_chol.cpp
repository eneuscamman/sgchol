#include <cassert>
#include "int_engine_test.hpp"
#include "utilities_for_tests.hpp"
#include "../batched_cholesky.hpp"
#include "../simple_cholesky.hpp"

int main(int argc, char ** argv) {

    assert(argc == 2);

    // Prepare the test integral engine by reading in the two-electron integrals
    // from the file provided as the first command-line argument.
    sgchol::tests::IntEngineTest ie(argv[1]);

    std::vector<double> tol_vec = {0.1, 0.05, 0.01, 0.005, 0.001, 5.0e-4, 1.0e-4, 5.0e-5, 1.0e-5, 5.0e-6, 1.0e-6, 5.0e-7, 1.0e-7};

    const bool use_pivots_for_simple = false;

    // evaluate the cholesky decomposition
    for (auto tol : tol_vec) {

      std::cout << "**********************************************************" << std::endl;
      std::cout << "Beginning test with tol = " << std::scientific << std::setprecision(4) << tol << std::endl;
      std::cout << "**********************************************************" << std::endl;

      // perform the batched factorization
      const bool verbose = true;
      auto fac = sgchol::batched_chol(&ie, tol, verbose);

      std::vector<double> dense_integrals;

      if (use_pivots_for_simple) {

        // use the pivots found in the batched factorization to guide a simple cholesky factorization
        std::vector<double> cf;
        const size_t nfac = sgchol::simple_chol(&ie, cf, tol, verbose, *fac.pivot_gcis);
        dense_integrals = sgchol::tests::rebuild_two_electron_integrals_simple(cf, ie.nao(), nfac);

      } else {

        // re-build the two-electron integrals from the cholesky factors provided by batched cholesky
        std::cout << "\nRe-building the two-electron integrals from the batched cholesky result..." << std::endl;
        fac.build_dense_4index_eris(dense_integrals);

      }

      ie.verify_two_electron_integrals(dense_integrals, tol);

    }

    std::cout << "Test of batched_chol passed!" << std::endl;

    return 0;

}