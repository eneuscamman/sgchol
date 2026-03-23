#include <iostream>
#include <iomanip>
#include <set>
#include <utility>
#include <algorithm>
#include <omp.h>
#include "bc_manager.hpp"
#include "../timers.hpp"

namespace sgchol {

// TODO: add documentation
void BatchedCholManager::create_post_dmc_mappings() {

    PrintOnDestructTimer timer("post-dense-mat-chol mappings");

    timer.toggle();

    // get a read-only reference to the first batch's data
    const BatchData & first_bd = bdv.at(0);

    // get the number of rows in the final Cholesky factor matrix
    n_final_rows = first_bd.nsig_aop;
    if ( n_final_rows < n_total_pivots ) {
        std::cerr << "Error in batched cholesky: n_final_rows < n_total_pivots" << std::endl;
        throw std::runtime_error("Error in batched cholesky: n_final_rows < n_total_pivots");
    }

    // Construct a vector that maps from the old pivot block column indices to
    // the new pivot block column indices that resulted from the dense matrix Cholesky factorization.
    pbci_old_to_new.assign(n_total_pivots, 0);
    for (size_t new_i = 0; new_i < n_total_pivots; new_i++) {
        pbci_old_to_new.at(pbci_new_to_old.at(new_i)) = new_i;
    }

    // Construct a vector that maps from pivots' global compound indices
    // to their rows in the final Cholesky factor matrix.
    // The mapping returns the flag value for gcis that are not pivots.
    gci_to_pbrow_admc.assign(n, ind_flag);
    for (size_t gci = 0; gci < n; gci++) {
        const size_t old_row = gci_to_pbrow_bdmc.at(gci);
        if ( old_row != ind_flag ) {
            gci_to_pbrow_admc.at(gci) = pbci_old_to_new.at(old_row);
        }
    }

    // Construct a vector that gives the post-dense-matrix-cholesky ordering of the pivot gcis.
    pivot_gcis_admc.assign(n_total_pivots, 0);
    for (size_t old_i = 0; old_i < n_total_pivots; old_i++) {
        pivot_gcis_admc.at(pbci_old_to_new.at(old_i)) = pivot_gcis_bdmc.at(old_i);
    }

    // Construct a vector that maps from significant, non-pivot gcis to
    // their rows in the final Cholesky factor matrix.
    // The mapping returns the flag value for gcis that are not significant
    // and for gcis that are pivots.
    sig_np_gcis_to_final_row.assign(n, ind_flag);
    {
        size_t k = n_total_pivots;
        for (size_t i = 0; i < first_bd.nsig_aop; i++) {
            const size_t gci = first_bd.sig_ao_gcis->at(i);
            if ( gci_to_pbrow_bdmc.at(gci) == ind_flag ) {
                sig_np_gcis_to_final_row.at(gci) = k++;
            }
        }
        if ( k != n_final_rows ) {
            std::cerr << "Error in batched cholesky: bad count when building sig_np_gcis_to_final_row" << std::endl;
            throw std::runtime_error("Error in batched cholesky: bad count when building sig_np_gcis_to_final_row");
        }
    }
    if (std::count(sig_np_gcis_to_final_row.begin(), sig_np_gcis_to_final_row.end(), ind_flag) + n_final_rows != n + n_total_pivots) {
        std::cerr << "Error in batched cholesky: bad count when setting up sig_np_gcis_to_final_row" << std::endl;
        throw std::runtime_error("Error in batched cholesky: bad count when setting up sig_np_gcis_to_final_row");
    }

    // Construct a vector that maps from the global compound indices of
    // significant AO pairs to their rows in the final Cholesky factor matrix.
    // For gcis that are not significant, the mapping returns the flag value.
    sig_gcis_to_final_row.assign(n, ind_flag);
    for (size_t gci = 0; gci < n; gci++) { // first do the pivot block rows
        const size_t pivot_row_old = gci_to_pbrow_bdmc.at(gci); // row before dense Cholesky factorization reordering
        if ( pivot_row_old != ind_flag ) {
            const size_t pivot_row = pbci_old_to_new.at(pivot_row_old); // row after reordering
            sig_gcis_to_final_row.at(gci) = pivot_row;
        }
    }
    for (size_t gci = 0; gci < n; gci++) { // then do the non-pivot block rows
        const size_t non_pivot_row = sig_np_gcis_to_final_row.at(gci);
        if ( non_pivot_row != ind_flag ) {
            sig_gcis_to_final_row.at(gci) = non_pivot_row;
        }
    }
    if (std::count(sig_gcis_to_final_row.begin(), sig_gcis_to_final_row.end(), ind_flag) + first_bd.nsig_aop != n) {
        std::cerr << "Error in batched cholesky: bad count when setting up sig_gcis_to_final_row" << std::endl;
        throw std::runtime_error("Error in batched cholesky: bad count when setting up sig_gcis_to_final_row");
    }

    PrintOnDestructTimer shell_pair_check_timer("checking pivot gci contiguousness");
    shell_pair_check_timer.toggle();

    // Function that helps to verify that gcis are grouped by shell pair.
    auto check_grouped_by_sp = [&](const std::vector<size_t> & supplied_gcis) {
        size_t sp_change_count = 0;
        std::set<std::pair<size_t,size_t> > sp_set;
        auto spl = std::make_pair(ind_flag, ind_flag);
        for ( auto gci : supplied_gcis ) {
            const size_t p = gci % nao;
            const size_t q = gci / nao;
            auto sp = std::make_pair(ao2shell.at(p), ao2shell.at(q));
            sp_set.insert(sp);
            if ( sp != spl ) {
                sp_change_count++;
                spl = sp;
            }
        }
        if ( sp_change_count != sp_set.size() ) {
            std::cerr << "Error in batched cholesky: pre-dense-matrix-cholesky pivot shell pairs don't group together" << std::endl;
            throw std::runtime_error("Error in batched cholesky: pre-dense-matrix-cholesky pivot shell pairs don't group together");
        }
    };

    // Verify that the pivot gcis in the pre-dense-matrix-cholesky ordering
    // are grouped contiguously by shell pair.
    check_grouped_by_sp(pivot_gcis_bdmc);

    // Verify that the below-pivot rows are grouped contiguously by shell pair.
    std::vector<size_t> below_pivot_gcis(n_final_rows - n_total_pivots, ind_flag);
    for (size_t gci = 0; gci < n; gci++) {
        const size_t row = sig_np_gcis_to_final_row.at(gci);
        if ( row != ind_flag ) {
            below_pivot_gcis.at(row - n_total_pivots) = gci;
        }
    }
    if ( std::any_of(below_pivot_gcis.begin(), below_pivot_gcis.end(), [=](size_t x) { return x == ind_flag; }) ) {
        std::cerr << "Error in batched cholesky: below-pivot gcis not all set" << std::endl;
        throw std::runtime_error("Error in batched cholesky: below-pivot gcis not all set");
    }
    check_grouped_by_sp(below_pivot_gcis);

}

} // end namespace sgchol
