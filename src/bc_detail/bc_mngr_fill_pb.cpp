#include <iostream>
#include <iomanip>
#include <set>
#include <algorithm>
#include <omp.h>
#include "bc_manager.hpp"
#include "../timers.hpp"

namespace sgchol {

// TODO: add documentation
void BatchedCholManager::fill_pivot_block() {

    PrintOnDestructTimer fill_pb_timer("copy saved ERIs to pivot block");

    fill_pb_timer.toggle();

    // ensure the total number of pivots matches those stored in batches
    verify_total_pivot_number(n_total_pivots, bdv);
    if ( n_total_pivots == 0 ) {
        std::cerr << "Error in batched_chol: n_total_pivots was zero" << std::endl;
        throw std::runtime_error("Error in batched_chol: n_total_pivots was zero");
    }

    // get storage for the pivot block
    storage_for_L.reset( new std::vector<double>(n_total_pivots * n_total_pivots, val_flag) );
    std::vector<double> & pivot_block = *storage_for_L;

    // set the pre-dense-matrix-cholesky ordering of the pivots in terms of their global compound indices
    pivot_gcis_bdmc.resize(n_total_pivots);
    {
        std::set<size_t> set_of_pivot_gcis;
        size_t i = 0;
        for (auto bd = bdv.begin(); bd != bdv.end(); bd++) {
            bd->pivot_ind_to_pivot_block_col.reset( new std::vector<size_t>() );
            for (auto p = bd->pivot_gcis->begin(); p != bd->pivot_gcis->end(); p++, i++) {
                pivot_gcis_bdmc.at(i) = *p;
                set_of_pivot_gcis.insert(*p);
                bd->pivot_ind_to_pivot_block_col->push_back(i);
            }
        }
        if ( i != pivot_gcis_bdmc.size() ) {
            std::cerr << "Error in fill_pivot_block: counting issue when ordering all pivot gcis" << std::endl;
            throw std::runtime_error("Error in fill_pivot_block: counting issue when ordering all pivot gcis");
        }
        if ( set_of_pivot_gcis.size() != pivot_gcis_bdmc.size() ) {
            std::cerr << "Error in fill_pivot_block: repeated pivot in full set of pivot gcis" << std::endl;
            throw std::runtime_error("Error in fill_pivot_block: repeated pivot in full set of pivot gcis");
        }
    }

    // Construct a vector that maps from global compound index values to rows in the pivot block
    // according to the pre-dense-matrix-cholesky ordering.
    // The mapping returns the flag value for gcis that are not part of the pivot block.
    gci_to_pbrow_bdmc.assign(n, ind_flag);
    for (size_t i = 0; i < pivot_gcis_bdmc.size(); i++) {
        gci_to_pbrow_bdmc.at(pivot_gcis_bdmc.at(i)) = i;
    }

    // copy the saved ERIs into the pivot block one batch at a time
    for (size_t i = 0; i < bdv.size(); i++) {

        // load this batch's saved ERIs from disk
        if ( use_disk )
            bdv.at(i).load_saved_eris_from_disk(i);
        else
            this->load_eris_from_memory(i, bdv.at(i));

        // fill saved ERIs into the pivot block
        sgchol::BatchData * const bd = &bdv.at(i);
        // perhaps could thread this loop?
        for (size_t j = 0; j < bd->npiv; j++) {
            const size_t jpos_in_pivot_block = bd->pivot_ind_to_pivot_block_col->at(j);
            // or maybe thread this loop?
            for (size_t k = 0; k < bd->nsig_aop; k++) {
                const size_t kpos_in_pivot_block = gci_to_pbrow_bdmc.at(bd->eri_row_gcis->at(k));
                if ( kpos_in_pivot_block != ind_flag ) {
                    const double val = bd->saved_eris->at(k + j * bd->nsig_aop);
                    const size_t pos = kpos_in_pivot_block + jpos_in_pivot_block * n_total_pivots;
                    pivot_block.at(pos) = val;
                }
            }
        }

        // deallocate the batch's saved ERIs (we'll load them again when we need them)
        bd->saved_eris.reset();

    }

    // use the matrix symmetry to fill in the rest of the pivot block
    for (size_t j = 0; j < n_total_pivots; j++) {
        for (size_t i = 0; i < j; i++) {
            const size_t ij = i + j * n_total_pivots;
            const size_t ji = j + i * n_total_pivots;
            if ( pivot_block.at(ij) != val_flag ) {
                pivot_block.at(ji) = pivot_block.at(ij);
            } else if ( pivot_block.at(ji) != val_flag ) {
                pivot_block.at(ij) = pivot_block.at(ji);
            }
        }
    }

    // verify that the pivot block is filled
    if ( std::any_of(pivot_block.begin(), pivot_block.end(), [=](double x) { return x == val_flag; }) ) {
        std::cerr << "Error while filling pivot block: pivot block not fully filled" << std::endl;
        throw std::runtime_error("Error in while filling pivot block pivot block not fully filled");
    }

}

} // end namespace sgchol
