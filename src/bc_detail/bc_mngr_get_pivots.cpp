#include <iostream>
#include <iomanip>
#include <set>
#include <algorithm>
#include <cmath>
#include <omp.h>
#include "bc_manager.hpp"
#include "../blas_interface.hpp"

namespace sgchol {

// TODO: add documentation
void BatchedCholManager::get_next_pivot(BatchData & currbd, size_t & ibi, size_t & sh_pair, double & val, size_t & gci) {

    ibi = 0;
    sh_pair = 0;
    val = -1.0;
    size_t p = nao + 4;
    size_t q = nao + 4;
    std::vector<size_t> pval_vec, qval_vec;
    for (size_t i = 0, c = 0; i < currbd.nact_shp; i++) {
        shell_pair_vec.at(i).get_p_and_q_vals(pval_vec, qval_vec);
        for (size_t j = 0; j < shell_pair_vec.at(i).naop(); j++, c++) {
            const double diag_val = shell_pair_vec.at(i).diag_vals->at(j);
            //std::cout << "checking gci " << std::setw(6) << ( pval_vec.at(j) + nao * qval_vec.at(j) )
            //            << "    diag_val = " << std::scientific << std::setprecision(8) << diag_val
            //            << std::endl;
            if (diag_val > val) {
                ibi = c;
                sh_pair = i;
                val = diag_val;
                p = pval_vec.at(j);
                q = qval_vec.at(j);
            }
        }
    }
    if ( p == nao + 4 ) {
        std::cerr << "Error in BatchedCholManager::get_next_pivot: get_next saw flag value p == nao + 4" << std::endl;
        throw std::runtime_error("Error in BatchedCholManager::get_next_pivot: get_next saw flag value p == nao + 4");
    }
    if ( shell_pair_vec.at(sh_pair).s1 < shell_pair_vec.at(sh_pair).s2 ) {
        std::cerr << "Error in BatchedCholManager::get_next_pivot: get_next found upper triangular shell pair" << std::endl;
        throw std::runtime_error("Error in BatchedCholManager::get_next_pivot: get_next found upper triangular shell pair");
    }
    if ( p < q ) {
        std::cerr << "Error in BatchedCholManager::get_next_pivot: get_next found p < q" << std::endl;
        throw std::runtime_error("Error in BatchedCholManager::get_next_pivot: get_next found p < q");
    }
    gci = p + nao * q;
    //std::cout << "get_next_pivot: p = " << p << "    q = " << q << "    val = " << val << "    gci = " << gci << "    ibi = " << ibi << "    sh_pair = " << sh_pair << std::endl;

}

// TODO: add documentation
void BatchedCholManager::get_batch_pivots(BatchData & currbd) {

    // set the vector length above which we use threaded BLAS level 1 calls
    const size_t min_len_for_threaded_blas1 = 128 * 128 * 32;

    // initialize a set for the pivots' in-batch indices
    std::set<size_t> batch_pivot_set;

    // determine the first pivot to use
    size_t next_pivot_ibi, next_shell_pair, next_pivot_gci;
    double next_diag_val;
    get_next_pivot(currbd, next_pivot_ibi, next_shell_pair, next_diag_val, next_pivot_gci);

    // Keep adding pivots and their associated incomplete cholesky factors
    // until the batch's diagonal values are all less than tol.
    while ( next_diag_val >= tol && currbd.pivot_ibis->size() < currbd.nact_aop ) {

        // We've already accounted for the effect of previous batches' Cholesky factors,
        // but we still need to subtract off the effects for the previous factors in this batch.
        const size_t j = next_pivot_ibi;
        for (auto ibi : *currbd.pivot_ibis) {
            
            // non BLAS version using loops (wee keep it here for reference)
            //for (size_t i = 0; i < currbd.nsig_aop; i++) {
            //    currbd.cfs->at(i + j * currbd.nsig_aop)
            //      -=   currbd.cfs->at(i + ibi * currbd.nsig_aop)
            //         * currbd.cfs->at(j + ibi * currbd.nsig_aop);
            //}

            // BLAS equivalent of commented out loops
            if (currbd.nsig_aop >= min_len_for_threaded_blas1)
                sgchol::blas::daxpy(currbd.nsig_aop, -1.0 * currbd.cfs->at(j + ibi * currbd.nsig_aop),
                                    currbd.cfs->data() + ibi * currbd.nsig_aop, 1,
                                    currbd.cfs->data() +   j * currbd.nsig_aop, 1);
            else
                sgchol::blas::ser::daxpy(currbd.nsig_aop, -1.0 * currbd.cfs->at(j + ibi * currbd.nsig_aop),
                                         currbd.cfs->data() + ibi * currbd.nsig_aop, 1,
                                         currbd.cfs->data() +   j * currbd.nsig_aop, 1);

        }

        // count this pivot and record it
        n_total_pivots++;
        currbd.record_next_pivot(next_pivot_gci, next_pivot_ibi);

        // print info if requested
        if (verbose) {
            std::cout << "adding pivot " << std::setw(6) << n_total_pivots
                    << ".    p = " << std::setw(4) << (next_pivot_gci % nao)
                    <<  "    q = " << std::setw(4) << (next_pivot_gci / nao)
                    << " diagonal = " << std::scientific << std::setprecision(4) << next_diag_val << std::endl;
        }

        // divide by the sqrt of the diagonal value
        const double sqrt_diag_val = std::sqrt(next_diag_val);
        if (currbd.nsig_aop >= min_len_for_threaded_blas1)
            sgchol::blas::dscal(currbd.nsig_aop, 1.0 / sqrt_diag_val, currbd.cfs->data() + j * currbd.nsig_aop, 1);
        else
            sgchol::blas::ser::dscal(currbd.nsig_aop, 1.0 / sqrt_diag_val, currbd.cfs->data() + j * currbd.nsig_aop, 1);
        //for (size_t i = 0; i < currbd.nsig_aop; i++) {
        //    currbd.cfs->at(i + j * currbd.nsig_aop) /= sqrt_diag_val;
        //}

        // add the pivot to the set and check for repeats
        batch_pivot_set.insert(j);
        if ( currbd.pivot_ibis->size() != batch_pivot_set.size() ) {
            std::cerr << "Error in batched_chol: repeated pivot" << std::endl;
            throw std::runtime_error("Error in batched_chol: repeated pivot");
        }

        // update diagonals for all significant shell pairs
        size_t c = 0;
        size_t i = 0;
        for ( ; i < currbd.nact_shp; i++) { // first do the active shell pairs
            double & mdv = shell_pair_vec.at(i).max_diag_val;
            mdv = -1.0;
            for (size_t k = 0; k < shell_pair_vec.at(i).naop(); k++, c++) {
                if ( batch_pivot_set.count(c) == 0 ) {
                    shell_pair_vec.at(i).diag_vals->at(k)
                        -= std::pow(currbd.cfs->at(c + j * currbd.nsig_aop), 2.0);
                } else {
                    shell_pair_vec.at(i).diag_vals->at(k) = 0.0;
                }
                mdv = std::max(mdv, shell_pair_vec.at(i).diag_vals->at(k));
            }
        }
        for ( ; i < currbd.nsig_shp; i++) { // then do the rest of the significant shell pairs
            double & mdv = shell_pair_vec.at(i).max_diag_val;
            mdv = -1.0;
            for (size_t k = 0; k < shell_pair_vec.at(i).naop(); k++, c++) {
                shell_pair_vec.at(i).diag_vals->at(k)
                    -= std::pow(currbd.cfs->at(c + j * currbd.nsig_aop), 2.0);
                mdv = std::max(mdv, shell_pair_vec.at(i).diag_vals->at(k));
            }
        }
        if ( c != currbd.nsig_aop ) {
            std::cerr << "Error in BatchedCholManager::get_batch_pivots: bad count when updating diagonals" << std::endl;
            throw std::runtime_error("Error in BatchedCholManager::get_batch_pivots: bad count when updating diagonals");
        }

        // determine the next pivot to use
        get_next_pivot(currbd, next_pivot_ibi, next_shell_pair, next_diag_val, next_pivot_gci);

    }

}

} // end namespace sgchol
