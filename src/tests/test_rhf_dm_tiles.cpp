#include <iostream>
#include <iomanip>
#include <fstream>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <vector>
#include "../local_jk/local_rhf_jk_build.hpp"
#include "../tile_grouper.hpp"
#include "../sparse_tile.hpp"
#include "utilities_for_tests.hpp"

void run_test(const char * C_file, const char * DM_file) {

    // define a system consisting of two water molecules
    std::string xyz = 
        "O      0.0000000000     0.0000000000     0.0000000000\n"
        "H      0.0000000000    -0.7500000000     0.5900000000\n"
        "H      0.0000000000     0.7600000000     0.5900000000\n"
        "O     10.0000000000     0.1000000000     0.2000000000\n"
        "H     10.0000000000    -0.6000000000     0.7700000000\n"
        "H     10.0000000000     0.8000000000     0.7600000000\n";

    // use the cc-pvdz basis set
    std::string basis = "cc-pvdz";

    // construct the AO tile grouper
    sgchol::AOTileGrouper aotg(xyz, basis);

    // get the number of AOs, MOs, and tile groups
    const size_t nao = aotg.nao();
    const size_t nmo = 10; // 5 for each water
    const size_t ntg = aotg.ntg();

    // read in the LCAO coefficient matrix from a file
    std::vector<double> C_storage = sgchol::tests::read_matrix(std::string(C_file), nao, nao);

    // read in the correct density matrix from a file
    std::vector<double> correct_DM = sgchol::tests::read_matrix(std::string(DM_file), nao, nao);

    // construct the density matrix tiles
    std::vector<sgchol::SparseTile2DCC> dm_tiles = sgchol::rhf_dm_tiles(aotg, nmo, C_storage.data(), 1.0e-10);

    // set the threshold for considering an error to be small
    const double err_thresh = 1.0e-8;

    // check each density matrix element
    for (size_t j = 0; j < nao; j++) {
        for (size_t i = 0; i < nao; i++) {
            // find the tile group indices and positions within the tile groups for i and j
            const size_t ti = aotg.OO_ao2tile(i);
            const size_t tj = aotg.OO_ao2tile(j);
            const size_t pi = aotg.OO_ao2tpos(i);
            const size_t pj = aotg.OO_ao2tpos(j);
            // make sure the tile indices make sense
            assert(ti < ntg);
            assert(tj < ntg);
            // get the corresponding density matrix tile
            const sgchol::SparseTile2DCC & tile = dm_tiles.at(ti + ntg * tj);
            // initialize the value to zero
            double val = 0.0;
            // if the tile is empty, then the correct value should be close to zero
            if (tile.empty()) {
                assert(std::abs(correct_DM.at(i + j * nao)) < err_thresh);
            // otherwise, the value in the tile should match the correct value
            } else {
                val = tile.data()[tile.cmpd_index(pi, pj)];
                const double err = std::abs(val - correct_DM.at(i + j * nao));
                if ( err >= err_thresh ) {
                    std::cerr << "Error in density matrix element (" << i << "," << j << "): computed " << val
                              << ",\nbut correct value was " << correct_DM.at(i + j * nao) << ",\nso error is " << err << std::endl;
                    throw std::runtime_error("density matrix element error too large");
                }
            }
            //// print the first column of each density matrix
            //if ( j == 0 ) {
            //  std::cout << std::setw(30) << std::setprecision(15) << std::scientific << correct_DM.at(i + j * nao) << "   "
            //            << std::setw(30) << std::setprecision(15) << std::scientific << val << std::endl;
            //}
        }
    }

}

int main(int argc, char ** argv) {

    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " <C matrix file> <correct DM matrix file>" << std::endl;
        return EXIT_FAILURE;
    }

    run_test(argv[1], argv[2]);

    std::cout << "Test of RHF density matrix tile construction passed!" << std::endl;

    return EXIT_SUCCESS;

}