#include <string>
#include <vector>
#include <iostream>
#include <iomanip>
#include <cassert>
#include <cstdlib>
#include <numeric>
#include <algorithm>
#include <chrono>
#include <omp.h>
#include "../eri_vault.hpp"

void test_eri_vault() {

    // prepare an xyz string for H2O + HF
    const std::string xyz = "O  0.0  0.0  0.0\n"
                            "H  0.0 -0.6  0.6\n"
                            "H  0.0  0.7  0.6\n"
                            "F  3.5  1.0  0.5\n"
                            "H  3.5  1.1  1.3\n";

    // prepare a basis set string
    std::string basis = "cc-pvdz";

    // get a reference to the ERI vault (this should reset the vault for this geometry and basis)
    sgchol::ERIVault & eri_vault = sgchol::ERIVault::get_vault(xyz, basis);

    // print the number of shells and AOs
    const size_t nshell = eri_vault.nshell();
    const size_t nao = eri_vault.nao();
    std::cout << "Number of shells: " << nshell << std::endl;
    std::cout << "Number of AOs:    " << nao << std::endl;
    for ( size_t s = 0; s < nshell; ++s )
        std::cout << "  Shell " << std::setw(3) << s << " has " << std::setw(2) << eri_vault.nao_in_shell(s) << " AOs" << std::endl;

    // evaluate the diagonal tiles (pq|pq)
    {
        auto start = std::chrono::high_resolution_clock::now();
        eri_vault.evaluate_diag_eri_tiles(true);
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed = end - start;
        std::cout << "Time to evaluate all diagonal (pq|pq) tiles: " << elapsed.count() << " seconds" << std::endl;
    }

    // inspect the (0,1|0,1) tile
    {
        auto tv_0_1_0_1 = eri_vault.get_tile(0, 1, 0, 1, nullptr, true);
        assert(tv_0_1_0_1.p->len(0) == 24);
        assert(tv_0_1_0_1.p->len(1) == 19);
        assert(tv_0_1_0_1.p->len(2) == 24);
        assert(tv_0_1_0_1.p->len(1) == 19);
        std::cout << "J Column 1-Norm for (0,1|0,1) tile: " << tv_0_1_0_1.p->jnorm1(0) << std::endl;
        std::cout << "K Column 1-Norm for (0,1|0,1) tile: " << tv_0_1_0_1.p->knorm1(0) << std::endl;
    }

    // inspect more tiles
    const double thresh = 1e-10;
    {
        auto tv_0_0_0_0 = eri_vault.get_tile(0, 0, 0, 0, nullptr, true);
        auto start = std::chrono::high_resolution_clock::now();
        auto tv_0_0_1_1 = eri_vault.get_tile(0, 0, 1, 1, nullptr, true);
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed_0011 = end - start;
        std::cout << "Time to get (0,0|1,1) tile: " << elapsed_0011.count() << " seconds" << std::endl;
        start = std::chrono::high_resolution_clock::now();
        auto tv_1_1_0_0 = eri_vault.get_tile(1, 1, 0, 0, nullptr, true);
        end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed_1100 = end - start;
        std::cout << "Time to get (1,1|0,0) tile: " << elapsed_1100.count() << " seconds" << std::endl;
        assert( std::abs( tv_0_0_0_0.p->at(6,3,1,15) - 1.314819712851939826e-01 ) < thresh );
        assert( std::abs( tv_0_0_1_1.p->at(1,4,0,1) + 5.477092371151234991e-04 ) < thresh );
        assert( tv_0_0_1_1.k.swap_pq   == false );
        assert( tv_0_0_1_1.k.swap_rs   == false );
        assert( tv_0_0_1_1.k.swap_pqrs == false );
        // note that the 1100 tile is actually stored as the 0011 tile, but with a swap flag set
        assert( std::abs( tv_1_1_0_0.p->at(1,4,0,1) + 5.477092371151234991e-04 ) < thresh );
        assert( tv_1_1_0_0.k.swap_pq   == false );
        assert( tv_1_1_0_0.k.swap_rs   == false );
        assert( tv_1_1_0_0.k.swap_pqrs == true );
    }

    // force a reset of the vault by changing the basis set
    basis = "6-31G";
    eri_vault.reset(xyz, basis);
    basis = "cc-pvdz";
    eri_vault.reset(xyz, basis);

    // evaluate all the unique tile quartets in parallel
    auto start = std::chrono::high_resolution_clock::now();
    const auto unique_tile_quartets = eri_vault.get_unique_tile_quartets();
    int nt_used = 1;
    # pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthread = omp_get_num_threads();
        if (tid == 0) nt_used = nthread;
        std::pair<size_t,size_t> tss = sgchol::thread_start_stop(unique_tile_quartets.size(), tid, nthread);
        for (size_t i = tss.first; i < tss.second; ++i) {
            const auto & tq = unique_tile_quartets.at(i);
            auto tv = eri_vault.get_tile(tq[0], tq[1], tq[2], tq[3], nullptr, true);
            assert(tv.k.swap_pq   == false);
            assert(tv.k.swap_rs   == false);
            assert(tv.k.swap_pqrs == false);
        }
    }
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed_all = end - start;
    std::cout << "Time to evaluate all unique tile quartets using " << nt_used << " threads: "
              << elapsed_all.count() << " seconds" << std::endl;


    // check some more integral values
    {
        auto tv_0_1_1_0 = eri_vault.get_tile(0, 1, 1, 0, nullptr, true);
        assert( tv_0_1_1_0.k.swap_pq   == false );
        assert( tv_0_1_1_0.k.swap_rs   == true );
        assert( tv_0_1_1_0.k.swap_pqrs == false );
        assert(tv_0_1_1_0.p->len(0) == 24);
        assert(tv_0_1_1_0.p->len(1) == 19);
        assert(tv_0_1_1_0.p->len(2) == 24);
        assert(tv_0_1_1_0.p->len(3) == 19);
        assert( std::abs( tv_0_1_1_0.p->at(7,15,8,14) - 3.324702765259858681e-07 ) < thresh );
        auto tv_1_1_1_0 = eri_vault.get_tile(1, 1, 1, 0, nullptr, true);
        assert( tv_1_1_1_0.k.swap_pq   == false );
        assert( tv_1_1_1_0.k.swap_rs   == true );
        assert( tv_1_1_1_0.k.swap_pqrs == true );
        assert(tv_1_1_1_0.p->len(0) == 24);
        assert(tv_1_1_1_0.p->len(1) == 19);
        assert(tv_1_1_1_0.p->len(2) == 19);
        assert(tv_1_1_1_0.p->len(3) == 19);
        assert( std::abs( tv_1_1_1_0.p->at(9,8,3,6) + 4.771217144973545034e-07 ) < thresh );
    }

}

int main() {

    test_eri_vault();

    std::cout << "\nAll tests of the ERI vault class passed!\n" << std::endl;

    return 0;

}