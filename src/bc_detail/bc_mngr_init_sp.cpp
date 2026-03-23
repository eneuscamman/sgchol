#include <iostream>
#include <iomanip>
#include <algorithm>
#include <omp.h>
#include "bc_manager.hpp"
#include "../utilities.hpp"
#include "../timers.hpp"

namespace sgchol {

// TODO: add documentation
void BatchedCholManager::initialize_shell_pairs(IntEngineBase * ie) {

    PrintOnDestructTimer timer("get shell pairs & diagonal ERIs");

    timer.toggle();

    // populate the shell pair vector withe the "lower triangle" of shell pairs
    shell_pair_vec.clear();
    for (size_t j = 0, ao_pos = 0; j < nshell; j++) {
        for (size_t i = j; i < nshell; i++) {
            shell_pair_vec.push_back(ShellPairInfo(i, j, ao_pos, shell_strts, shell_stops));
            ao_pos += shell_pair_vec.back().naop();
        }
    }
    
    // initialize the diagonal values and record the largest one
    biggest_original_diag = 0.0;
    #pragma omp parallel
    {
        double big_diag = 0.0;
        const int tid = omp_get_thread_num();
        const int nthread = omp_get_num_threads();
        auto tss = sgchol::thread_start_stop(shell_pair_vec.size(), tid, nthread);
        for (size_t i = tss.first; i < tss.second; i++) {
            shell_pair_vec.at(i).fill_diag_lt(ie, *work.at(tid));
            big_diag = std::max(big_diag, shell_pair_vec.at(i).max_diag_val);
        }
        #pragma omp critical
        {
            biggest_original_diag = std::max(big_diag, biggest_original_diag);
        }
    }

    // set the value flag to a value larger than the largest ERI value
    val_flag = biggest_original_diag * 100.0 + 100.0;

}

} // end namespace sgchol