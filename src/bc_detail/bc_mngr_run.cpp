#include <iostream>
#include <iomanip>
#include <omp.h>
#include "bc_manager.hpp"
#include "../fileio/scratch_handling.hpp"
#include "../timers.hpp"

namespace sgchol {

/**
 * @brief Runs the batched Cholesky decomposition algorithm for electron repulsion integrals (ERIs).
 * 
 * @param ie Pointer to the integral engine used for ERI evaluation
 * @param result Output parameter to store the final Cholesky decomposition results
 * 
 */
void BatchedCholManager::run(IntEngineBase * ie, BatchedResult & result) {

    auto piv_timer = std::make_unique<PrintOnDestructTimer>("determine batch pivots");
    auto sub_timer = std::make_unique<PrintOnDestructTimer>("subtract previous batch cfs");
    auto eri_timer = std::make_unique<PrintOnDestructTimer>("batch ERI evaluation");
    auto srt_timer = std::make_unique<PrintOnDestructTimer>("sort for next batch");
    auto trd_timer = std::make_unique<PrintOnDestructTimer>("trim and save ERIs");

    std::cout << std::endl;
    std::cout << "Performing batched Cholesky decomposition of the ERIs." << std::endl;
    std::cout << "Requested tolerance is " << std::scientific << std::setprecision(4) << tol << std::endl;
    std::cout << std::endl;

    // check that the tolerance is positive
    if (tol <= 0.0) {
        std::cerr << "Error running batched cholesky: tol must be positive" << std::endl;
        throw std::runtime_error("Error running batched cholesky: tol must be positive");
    }

    // prepare the scratch directory (note this deletes all files in the existing scratch directory)
    //scratch_prep_timer.toggle();
    if ( use_disk )
        sgchol::prepare_scratch_dir();
    //scratch_prep_timer.toggle();
    
    // perform engine initialization for each thread
    ie->initialize_for_all_threads();
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthread = omp_get_num_threads();
        if (verbose && tid == 0) {
            std::cout << "Using " << nthread << " threads" << std::endl << std::endl;
        }
    }

    // initialize the shell pairs and their diagonal ERI values
    initialize_shell_pairs(ie);

    // prepare one batch of pivots at a time
    while ( bdv.empty() ? true : bdv.back().nsig_shp > 0 ) {

        // set the batch number
        const size_t batch_num = bdv.size();

        // get an object to hold data for this batch
        sgchol::BatchData currbd;

        // set the suggested batch size
        const size_t sugg_batch_size = 32;

        // Prepare to process another batch of shell pairs.
        // This also updates the shell pair ordering.
        srt_timer->toggle();
        const bool need_another_batch = prepare_for_next_batch(sugg_batch_size, currbd);
        srt_timer->toggle();

        // if no more batches are needed, then we're done finding pivots
        if ( ! need_another_batch ) break;

        // evaluate ERIs needed by the next batch
        eri_timer->toggle();
        compute_batch_integrals(ie, currbd);
        eri_timer->toggle();

        // subtract off the effect of the previous batches' Cholesky factors
        sub_timer->toggle();
        subtract_previous_batch_cfs(currbd);
        sub_timer->toggle();

        // determine which AO pairs from this batch to use as pivots
        piv_timer->toggle();
        get_batch_pivots(currbd);
        piv_timer->toggle();

        // Now that we know which pairs are pivots, shrink the batch's storage to the minimum needed
        // and order the new pivots so that pivots from the same shell pair are grouped together.
        trd_timer->toggle();
        currbd.trim(nao, ao2shell);

        // we don't need the saved ERIs until later, so store them for now
        if ( use_disk )
            currbd.send_saved_eris_to_disk(batch_num);
        else
            this->save_eris_to_memory(batch_num, currbd);
        trd_timer->toggle();

        // append this batch's data to the vector of batch data
        bdv.push_back(currbd);

    }

    // print the results of some timers
    srt_timer.reset();
    eri_timer.reset();
    sub_timer.reset();
    piv_timer.reset();
    trd_timer.reset();

    // The cholesky factors built while finding the pivots are no longer needed.  Deallocate them.
    for (auto bd = bdv.begin(); bd != bdv.end(); bd++) {
        bd->cfs.reset();
    }

    // fill the pivot block by loading the stored ERIs from disk
    fill_pivot_block();

    // Perform dense matrix cholesky factorization on the pivot block.
    // Note that this reorders the rows and columns in the pivot block.
    dense_matrix_cholesky();

    // Set up new mappings for the post-dense-mat-cholesky ordering.
    create_post_dmc_mappings();

    // copy the disked ERIs we have into the below-pivot block of the final Cholesky factor matrix
    saved_ERIs_into_below_pivot();

    // evaluate the remaining ERIs for the below-pivot block of the final Cholesky factor matrix
    calculate_remaining_ERIs_below_pivot(ie);

    // Finalize the cholesky factors by repeating the dense matrix cholesky factorization
    // math in the below-pivot block.
    finalize_cholesky_factors();

    // prepare the result
    prepare_result(result);

    // perform integral engine finalization for each thread
    ie->finalize_for_all_threads();

    if (verbose) {
        std::cout << std::endl;
    }

}

/**
 * @brief Saves evaluated ERIs to memory storage for later retrieval.
 * 
 * @param batch_num The batch number to use as the storage key
 * @param bd Reference to the BatchData object containing the ERIs to save
 */
void BatchedCholManager::save_eris_to_memory(const size_t batch_num, BatchData & bd) {

    // make sure we haven't already stored these ERIs
    if ( eri_memory_storage.find(batch_num) != eri_memory_storage.end() ) {
        std::cerr << "Error in save_eris_to_memory: ERIs for batch " << batch_num << " already stored" << std::endl;
        throw std::runtime_error("Error in save_eris_to_memory: ERIs for batch already stored");
    }

    // store the ERIs in memory
    eri_memory_storage[batch_num] = bd.saved_eris;

    // clear the batch's saved_eris pointer
    bd.saved_eris.reset();

}

/**
 * @brief Loads evaluated ERIs from memory storage for a given batch.
 * 
 * @param batch_num The batch number to use as the storage key
 * @param bd Reference to the BatchData object to load the ERIs into
 */
void BatchedCholManager::load_eris_from_memory(const size_t batch_num, BatchData & bd) {

    // find the ERIs in memory
    auto it = eri_memory_storage.find(batch_num);
    if ( it == eri_memory_storage.end() ) {
        std::cerr << "Error in load_eris_from_memory: ERIs for batch " << batch_num << " not stored" << std::endl;
        throw std::runtime_error("Error in load_eris_from_memory: ERIs for batch not stored");
    }

    // load the ERIs from memory
    bd.saved_eris.reset();
    bd.saved_eris = it->second;

}

} // end namespace sgchol
