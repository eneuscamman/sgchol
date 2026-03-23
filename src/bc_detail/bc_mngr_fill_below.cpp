#include <iostream>
#include <iomanip>
#include <cmath>
#include <omp.h>
#include "bc_manager.hpp"
#include "../timers.hpp"
#include "../fileio/scratch_handling.hpp"

namespace sgchol {

// TODO: add documentation
void BatchedCholManager::saved_ERIs_into_below_pivot() {

    PrintOnDestructTimer fill_timer("copy saved ERIs to below-pivot block");
    PrintOnDestructTimer expand_timer("expand L to full size");

    expand_timer.toggle();

    // Enlarge the cholesky factor storage so the below-pivot elements will fit.
    // Note that this preserves the pivot block data.
    storage_for_L->resize(n_final_rows * n_total_pivots, val_flag);
    std::cout << "final chol. factor storage: "
              << std::setprecision(1)
              << 1.0 * storage_for_L->size() * sizeof(double) / 1024.0 / 1024.0
              << " MB" << std::endl;

    // get a reference to the final cholesky factor storage
    std::vector<double> & final_chol_block = *storage_for_L;

    // ensure there is at least one pivot
    if ( n_total_pivots < 1 ) {
        std::cerr << "Error in fill_ERIs_below_pivot: there are no pivots." << std::endl;
        throw std::runtime_error("Error in fill_ERIs_below_pivot: there are no pivots.");
    }

    // If necessary, rearrange the pivot block data into its proper
    // place in the final cholesky factor storage.
    if ( n_total_pivots < n_final_rows ) {
        for (size_t j = n_total_pivots-1; j > 0; j--) {
            for (size_t i = n_total_pivots-1; true; i--) {
                const size_t pos_fr = i + j * n_total_pivots;
                const size_t pos_to = i + j * n_final_rows;
                final_chol_block.at(pos_to) = final_chol_block.at(pos_fr);
                final_chol_block.at(pos_fr) = val_flag;
                if ( i == 0 ) break;
            }
        }
    }

    expand_timer.toggle();
    fill_timer.toggle();

    // get a read-only reference to the first batch's data
    const BatchData & first_bd = bdv.at(0);

    // get a vector of ERI files to delete
    std::vector<std::string> eri_filenames;
    std::vector<size_t> eri_memkeys;

    // Batch by batch, load already-calculated ERIs into the out-of pivot block.
    for (size_t f = 0; f < bdv.size(); f++) {

        // get a pointer to the batch data object
        BatchData * const bd = &bdv.at(f);

        // Load this batch's saved ERIs from disk.
        if ( use_disk )
            bd->load_saved_eris_from_disk(f);
        else
            this->load_eris_from_memory(f, *bd);

        // loop over batch's ERI columns
        #pragma omp parallel for
        for (size_t bcol = 0; bcol < bd->npiv; bcol++) {

            const int tid = omp_get_thread_num();

            // get the global compound index for the ERI column
            const size_t bcol_gci = bd->pivot_gcis->at(bcol);

            // Get the row in the pivot block this ERI column corresponded to
            // before the dense Cholesky factorization reordering.
            const size_t bcol_pbrow_old = gci_to_pbrow_bdmc.at(bcol_gci);
            if ( bcol_pbrow_old == ind_flag ) {
                #pragma omp critical
                {
                    std::cerr << "Error in batched cholesky: bcol_gci was not a pivot" << std::endl;
                    throw std::runtime_error("Error in batched cholesky: bcol_gci was not a pivot");
                }
            }

            // get the column in the cholesky factor matrix that this ERI column now corresponds to
            const size_t cfcol = pbci_old_to_new.at(bcol_pbrow_old);

            // loop over the batch's ERI rows
            for (size_t brow = 0; brow < bd->nsig_aop; brow++) {

                // get the global compound index for the ERI row
                const size_t brow_gci = bd->eri_row_gcis->at(brow);

                // get the row in the final chol factor matrix this ERI row corresponds to
                const size_t cfrow = sig_np_gcis_to_final_row.at(brow_gci);

                // nothing to do for rows that were chosen as pivots
                if (cfrow == ind_flag) continue;

                // get the ERI value
                const double val = bd->saved_eris->at(brow + bcol * bd->nsig_aop);

                // put the ERI value into the final Cholesky factor matrix
                final_chol_block.at(cfrow + cfcol * n_final_rows) = val;

            }

        }

        // We no longer need this batch's stored ERIs.
        // Deallocate them and mark the scratch file for deletion.
        bd->saved_eris.reset();
        if ( use_disk )
            eri_filenames.push_back(bd->eri_fname(f));
        else
            eri_memkeys.push_back(f);
        //bd->erase_eris_from_disk(f);

    }

    // delete saved ERIs
    if ( use_disk ) {
        delete_scratch_files(eri_filenames);
    } else {
        for ( auto key : eri_memkeys )
            eri_memory_storage.erase(key);
        if ( eri_memory_storage.size() != 0 ) {
            std::cerr << "Error in fill_ERIs_below_pivot: eri_memory_storage not fully cleared" << std::endl;
            throw std::runtime_error("Error in fill_ERIs_below_pivot: eri_memory_storage not fully cleared");
        }
    }

    fill_timer.toggle();

}

} // end namespace sgchol