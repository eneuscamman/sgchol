#include <iostream>
#include <iomanip>
#include <fstream>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <vector>
#include "../local_jk/local_rhf_jk_build.hpp"
#include "../tile_grouper.hpp"
#include "utilities_for_tests.hpp"

void run_test(const std::string & xyz, const std::string & basis, const size_t nmo, const double tol, const char * C_file, const char * J_file, const char * K_file) {

    // create the tile grouper
    sgchol::AOTileGrouper aotg(xyz, basis);

    // get the number of AOs and tile groups
    const size_t nao = aotg.nao();
    const size_t ntg = aotg.ntg();

    // read in the LCAO coefficient matrix from a file
    std::vector<double> C = sgchol::tests::read_matrix(std::string(C_file), nao, nao);

    // read in the correct J and K matrices from files
    std::vector<double> correct_J = sgchol::tests::read_matrix(std::string(J_file), nao, nao);
    std::vector<double> correct_K = sgchol::tests::read_matrix(std::string(K_file), nao, nao);

    // allocate space to hold J and K
    std::vector<double> J(nao*nao, 0.0);
    std::vector<double> K(nao*nao, 0.0);

    // build J and K
    const bool verbose = true;
    sgchol::local_rhf_jk_build(xyz, basis, nao, nmo, tol, C.data(), J.data(), K.data(), verbose);

    // print the J and K matrices
    std::cout << std::endl;
    std::cout << "Printing errors in J matrix:" << std::endl;
    for (size_t i = 0; i < nao; i++) {
        for (size_t j = 0; j < nao; j++)
            std::cout << std::scientific << std::setw(12) << std::setprecision(2)
                      << ( J.at(i + nao * j) - correct_J.at(i + nao * j) );
        std::cout << std::endl;
    }
    std::cout << std::endl;
    std::cout << "Printing errors in K matrix:" << std::endl;
    for (size_t i = 0; i < nao; i++) {
        for (size_t j = 0; j < nao; j++)
            std::cout << std::scientific << std::setw(12) << std::setprecision(2)
                      << ( K.at(i + nao * j) - correct_K.at(i + nao * j) );
         std::cout << std::endl;
    }
    std::cout << std::endl;

    // check that the computed J and K matrices match the correct ones within the tolerance
    bool badJ = false;
    bool badK = false;
    for (size_t j = 0; j < nao; j++) {
    for (size_t i = 0; i < nao; i++) {
        if (std::abs( J.at(i + nao * j) - correct_J.at(i + nao * j) ) > tol) {
            std::cout << "J(" << i << "," << j << ") = " << std::setprecision(18) << J.at(i + nao * j)
                      << "\ndoes not match correct value of " << std::setprecision(18) << correct_J.at(i + nao * j)
                      << std::endl;
            badJ = true;
        }
        if (std::abs( K.at(i + nao * j) - correct_K.at(i + nao * j) ) > tol) {
            std::cout << "K(" << i << "," << j << ") = " << std::setprecision(18) << K.at(i + nao * j)
                      << "\ndoes not match correct value of " << std::setprecision(18) << correct_K.at(i + nao * j)
                      << std::endl;
            badK = true;
        }
    } }
    if (badJ) std::cerr << "Error in J matrix!" << std::endl;
    if (badK) std::cerr << "Error in K matrix!" << std::endl;
    if (badJ || badK ) std::exit(EXIT_FAILURE);

}

int main(int argc, char ** argv) {

    // ensure correct number of command line arguments
    if (argc != 7) {
        std::cerr << "Usage: " << argv[0] << "  <C matrix file>  <J matrix file>  <K matrix file>  <C matrix file>  <J matrix file>  <K matrix file>" << std::endl;
        return EXIT_FAILURE;
    }

    // set the cc-pvdz basis set
    std::string basis = "cc-pvdz";

    // test the formaldehyde J and K build
    run_test("C  0.0  0.0  0.0\n"
             "O  0.0  1.3  0.0\n"
             "H  0.9 -0.5  0.1\n"
             "H -0.8 -0.5  0.0\n",
             basis, 8, 1.0e-9, argv[1], argv[2], argv[3]);
    std::cout << "Formaldehyde test of local RHF J and K build passed!" << std::endl;

    // test the FHFH J and K build
    run_test("F  0.0  0.0  0.0\n"
             "H  1.0  0.0  0.0\n"
             "F  0.0  4.0  0.5\n"
             "H  0.9  4.0  0.7\n",
             basis, 10, 1.0e-4, argv[4], argv[5], argv[6]);
    std::cout << "FHFH test of local RHF J and K build passed!" << std::endl;

    return EXIT_SUCCESS;

}