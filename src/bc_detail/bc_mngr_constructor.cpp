#include <iostream>
#include <iomanip>
#include <omp.h>
#include "bc_manager.hpp"

namespace sgchol {

// TODO: add documentation
BatchedCholManager::BatchedCholManager(IntEngineBase * ie, const double tol_in, const bool verb_in, const bool use_disk_in)
 //: unordered_set_timer("unordered set operations")
{

    // set up various data members
    tol = tol_in;
    nao = ie->nao();
    nshell = ie->nshell();
    n = nao * nao;
    verbose = verb_in;
    use_disk = use_disk_in;
    ie->get_shell_starts_and_stops(shell_strts, shell_stops);
    ao2shell = ie->get_ao_to_shell_map();
    n_total_pivots = 0;
    ind_flag = n + 4;

    // initialize up work vectors for threads
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthread = omp_get_num_threads();
        if (tid == 0) {
            work.resize(nthread);
            workst.resize(nthread);
        }
        #pragma omp barrier
        work.at(tid).reset( new std::vector<double>() );
        workst.at(tid).reset( new std::vector<size_t>() );
    }

    // print some info
    if (verbose) {
        std::cout << "Dimension of the ERI \"matrix\" is " << n << std::endl << std::endl;
        std::cout << "Shell Number     AO start    AO end" << std::endl;
        for (size_t i = 0; i < shell_strts.size(); i++) {
            std::cout << std::setw(10) << i << "       "
                      << std::setw(6) << shell_strts.at(i) << "      "
                      << std::setw(5) << shell_stops.at(i) << std::endl;
        }
        std::cout << std::endl;
    }

}

} // end namespace sgchol