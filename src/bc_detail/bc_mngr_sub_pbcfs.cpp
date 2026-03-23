#include <iostream>
#include <iomanip>
#include <omp.h>
#include "bc_manager.hpp"
#include "../blas_interface.hpp"

namespace sgchol {

// TODO: add documentation
void BatchedCholManager::subtract_previous_batch_cfs(BatchData & currbd) {

    //prev_batch_subtract_timer.toggle();
    for (size_t f = 0; f < bdv.size(); f++) {

        // non BLAS version using loops (we keep it here for reference)
        //for (size_t cf = 0; cf < bdv.at(f).npiv; cf++) {
        //    for (size_t j = 0; j < currbd.nact_aop; j++) {
        //        for (size_t i = 0; i < currbd.nsig_aop; i++) {
        //            currbd.cfs->at(i + j * currbd.nsig_aop)
        //              -=   bdv.at(f).cfs->at(i + cf * bdv.at(f).nsig_aop)
        //                 * bdv.at(f).cfs->at(j + cf * bdv.at(f).nsig_aop);
        //        }
        //    }
        //}

        // BLAS equivalent of commented out loops
        sgchol::blas::dgemm('N', 'T', currbd.nsig_aop, currbd.nact_aop, bdv.at(f).npiv,
                            -1.0, bdv.at(f).cfs->data(), bdv.at(f).nsig_aop,
                                  bdv.at(f).cfs->data(), bdv.at(f).nsig_aop,
                             1.0, currbd.cfs->data(), currbd.nsig_aop);

    }
    //prev_batch_subtract_timer.toggle();

}

} // end namespace sgchol
