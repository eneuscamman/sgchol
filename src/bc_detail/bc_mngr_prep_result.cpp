#include <iostream>
#include <iomanip>
#include <algorithm>
#include <omp.h>
#include "bc_manager.hpp"

namespace sgchol {

// TODO: add documentation
void BatchedCholManager::prepare_result(BatchedResult & result) {

    result.nao = nao;
    result.nfactor = n_piv_used;
    result.nsig_aop = n_final_rows;
    result.tol = tol;
    result.L = storage_for_L;
    result.pvals.reset( new std::vector<size_t>(n_final_rows, ind_flag) );
    result.qvals.reset( new std::vector<size_t>(n_final_rows, ind_flag) );
    for (size_t gci = 0; gci < n; gci++) {
        const size_t row = sig_gcis_to_final_row.at(gci);
        if ( row != ind_flag ) {
            result.pvals->at(row) = gci % nao;
            result.qvals->at(row) = gci / nao;
        }
    }
    if ( std::any_of(result.pvals->begin(), result.pvals->end(), [=](size_t x) { return x == ind_flag; }) ) {
        std::cerr << "Error in batched cholesky: result.pvals not fully filled" << std::endl;
        throw std::runtime_error("Error in batched cholesky: result.pvals not fully filled");
    }

    result.pivot_gcis.reset( new std::vector<size_t>() );
    for (auto bd = bdv.begin(); bd != bdv.end(); bd++) {
        result.pivot_gcis->insert(result.pivot_gcis->end(), bd->pivot_gcis->begin(), bd->pivot_gcis->end());
    }
    if ( result.pivot_gcis->size() != n_total_pivots ) {
        std::cerr << "Error in batched cholesky: result.pivot_gcis has wrong size" << std::endl;
        throw std::runtime_error("Error in batched cholesky: result.pivot_gcis has wrong size");
    }

}

} // end namespace sgchol
