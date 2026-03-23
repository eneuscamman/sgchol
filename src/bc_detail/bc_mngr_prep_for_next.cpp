#include <iostream>
#include <iomanip>
#include <algorithm>
#include <numeric>
#include <omp.h>
#include "bc_manager.hpp"
#include "../utilities.hpp"
#include "../timers.hpp"

namespace sgchol {

/**
 * @brief Prepares the manager for the next batch of shell pairs.
 *
 * Checks whether another batch of shell pairs is needed and, if so,
 * reorders the shell pairs in the new and previous batches so that
 * the most significant among the remaining pairs come first.
 * The first so many of thesse are set as the active pairs for the next batch.
 *
 * @param batch_size The suggested minimum batch size for the next batch.
 * @param currbd The batch data object for the next batch.
 * @return true if another batch is needed, false otherwise
 */
bool BatchedCholManager::prepare_for_next_batch(const size_t batch_size, BatchData & currbd) {

    //auto actual_sort_timer = std::make_unique<PrintOnDestructTimer>("actual sort in prepare_for_next_batch");
    //auto threading_timer   = std::make_unique<PrintOnDestructTimer>("threaded part of prepare_for_next_batch");

    // make sure the previous batch has at least as many significant pairs as active pairs
    if ( !bdv.empty() ) {
        bdv.back().check_active_vs_significant();
    }

    // Get the number of active and significant shell pairs in the previous batch.
    // Note that, if this is the first batch, then the "previous batch"
    // is considered to have had no active pairs but had all pairs marked as significant.
    const size_t prev_nact_shp = ( bdv.empty() ?                     0 : bdv.back().nact_shp );
    const size_t prev_nsig_shp = ( bdv.empty() ? shell_pair_vec.size() : bdv.back().nsig_shp );

    // To determine which shell pairs to include in the next batch,
    // we will re-order the shell pairs so that the remaining significant ones come first.
    // To start, get the range of pairs that need to be sorted.
    auto sort_start = shell_pair_vec.begin() + prev_nact_shp;
    auto sort_end   = shell_pair_vec.begin() + prev_nsig_shp;

    // Create a copy of the part of the shell pair vector that still has significant diagonals.
    // Note that we create a copy because, if we end up not needing another batch,
    // we don't want the sort to upset the ordering we already have.
    std::vector<ShellPairInfo> still_significant(sort_start, sort_end);
    
    // Sort the still-significant shell pairs and extract the largest diagonal.
    //actual_sort_timer->toggle();
    std::sort(still_significant.begin(), still_significant.end(), grtr_sp_diags);
    const double biggest_diag_at_start_of_batch
            = ( still_significant.size() > 0 ? still_significant.begin()->max_diag_val : 0.0 );
    //actual_sort_timer->toggle();

    // note: this is now set in the initialize_shell_pairs function
    //if ( bdv.empty() ) {
    //    biggest_original_diag = biggest_diag_at_start_of_batch;
    //}

    // If the biggest diagonal is below threshold, we're done finding pivots.
    // Return false to indicate that no more batches are needed.
    if ( biggest_diag_at_start_of_batch < tol )
        return false;
    
    // Otherwise, start by putting the sorted still-significant shell pairs back
    // into the vector of all shell pairs.
    std::copy(still_significant.begin(), still_significant.end(), sort_start);

    // Set up the significant pairs for this batch.
    const double sig_tol = tol * tol / biggest_diag_at_start_of_batch;
    currbd.prep_sig_pairs(sig_tol, nao, still_significant);
    if (verbose) {
        std::cout << "for batch " << (bdv.size()+1)
                    << " found " << currbd.nsig_shp << " significant shell pairs and "
                                << currbd.nsig_aop << " significant AO pairs" << std::endl;
    }

    // get the start and end of the range of shell pairs that are significant in this batch
    auto sig_start = sort_start;
    auto sig_end   = sort_start + currbd.nsig_shp;

    // Reorder the shell pairs so that the remaining significant ones come first,
    // followed by those that were active in the previous batch,
    // followed by the newly insignificant ones,
    // followed by the others.
    // Note we don't change the ordering of the others.
    size_t n_sp_reordered, n_ao_reordered;
    {
        auto old_start = shell_pair_vec.begin();
        auto old_end   = sort_end;
        std::vector<ShellPairInfo> new_order(old_start, old_end);
        auto new_ptr = new_order.begin();
        // remaining significant shell pairs
        for (auto old_ptr = sig_start; old_ptr != sig_end; old_ptr++) {
            *new_ptr++ = *old_ptr;
        }
        // shell pairs active in the previous batch
        old_start = shell_pair_vec.begin();
        old_end = old_start + prev_nact_shp;
        for (auto old_ptr = old_start; old_ptr != old_end; old_ptr++) {
            *new_ptr++ = *old_ptr;
        }
        // newly insignificant shell pairs
        for (auto old_ptr = sig_end; old_ptr != sort_end; old_ptr++) {
            *new_ptr++ = *old_ptr;
        }
        if ( new_ptr != new_order.end() ) {
            std::cerr << "Error in update_shell_pair_order: new_ptr != new_order.end()" << std::endl;
            throw std::runtime_error("Error in update_shell_pair_order: new_ptr != new_order.end()");
        }
        // count the number of shell pairs and AO pairs being reordered
        n_sp_reordered = new_order.size();
        n_ao_reordered = std::accumulate(new_order.begin(), new_order.end(), size_t(0),
                                        [](size_t sum, const ShellPairInfo & spi)
                                        { return sum + spi.naop(); }
                                    );
        // now update the order
        std::copy(new_order.begin(), new_order.end(), shell_pair_vec.begin());
    }

    // get a vector that tells us how to reorder the data stored for previous batches
    std::vector<size_t> order_guide;
    {
        const size_t flagval = n_ao_reordered + 4;
        order_guide.assign(n_ao_reordered, flagval);
        size_t x = 0;
        for (auto spi = shell_pair_vec.begin(); spi != shell_pair_vec.begin() + n_sp_reordered; spi++) {
            const size_t ystart = spi->aop_start;
            const size_t yend   = ystart + spi->naop();
            for (size_t y = ystart; y < yend; y++, x++) {
                // element that is at position y should be moved to position x
                order_guide.at(y) = x;
            }
        }
        if (x != n_ao_reordered) {
            #pragma omp critical
            {
                std::cerr << "Error in update_shell_pair_order: x != n_ao_reordered" << std::endl;
                throw std::runtime_error("Error in update_shell_pair_order: x != n_ao_reordered");
            }
        }
        for (auto check = order_guide.begin(); check != order_guide.end(); check++) {
            if ( *check == flagval ) {
                #pragma omp critical
                {
                    std::cerr << "Error in update_shell_pair_order: found a flag value in order_guide" << std::endl;
                    throw std::runtime_error("Error in update_shell_pair_order: found a flag value in order_guide");
                }
            }
        }
    }

    //threading_timer->toggle();

//    // determine how many threads are available
//    int nthreads;
//    # pragma omp parallel
//    {
//        const int tid = sgchol::get_thread_num();
//        if ( tid == 0 ) nthreads = sgchol::get_num_threads();
//    }
//
//    // reorder the storage in previous batches to match the new shell pair order
//    const size_t min_reorder_work_per_thread = 128 * 128 * 16;
//    size_t work_to_do_for_reorder = 0;
//    for (size_t f = 0; f < bdv.size(); f++)
//        work_to_do_for_reorder += ( 3 * n_ao_reordered + 2 * n_ao_reordered * bdv.at(f).npiv );
//    const int nthreads_for_reorder = sgchol::max_threads_with_min_work(nthreads, work_to_do_for_reorder, min_reorder_work_per_thread);
//    # pragma omp parallel for num_threads(nthreads_for_reorder) schedule(static)
//    for (size_t f = 0; f < bdv.size(); f++) {
//        const int tid = omp_get_thread_num();
//        bdv.at(f).reorder(n_ao_reordered, order_guide, *work.at(tid), *workst.at(tid));
//    }

    //threading_timer->toggle();

    // non-threaded reorder of previous batches
    for (size_t f = 0; f < bdv.size(); f++) {
        const int tid = 0;
        bdv.at(f).reorder(n_ao_reordered, order_guide, *work.at(tid), *workst.at(tid));
    }

    // update the shell pairs' AO pair starting positions to match the new shell pair order
    {
        size_t x = 0;
        for (size_t i = 0; i < n_sp_reordered; i++) {
            shell_pair_vec.at(i).aop_start = x;
            x += shell_pair_vec.at(i).naop();
        }
        if (x != n_ao_reordered) {
            std::cerr << "Error in update_shell_pair_order: wrong final x value when updating AO start positions" << std::endl;
            throw std::runtime_error("Error in update_shell_pair_order: wrong final x value when updating AO start positions");
        }
    }

    // Get the number of shell pairs and AO pairs to process in this batch.
    currbd.get_active_pairs(batch_size, shell_pair_vec);

    // Return true to indicate that another batch is needed.
    return true;

}

} // end namespace sgchol