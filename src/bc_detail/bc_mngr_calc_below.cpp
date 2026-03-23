#include <iostream>
#include <iomanip>
#include <algorithm>
#include <numeric>
#include <omp.h>
#include "bc_manager.hpp"
#include "../utilities.hpp"
#include "../timers.hpp"

namespace sgchol {

// TODO: add documentation
void BatchedCholManager::calculate_remaining_ERIs_below_pivot(IntEngineBase * ie) {

    PrintOnDestructTimer verification_timer("verify cfs all filled");
    PrintOnDestructTimer eri_timer("calc other below-pivot block ERIs");
    PrintOnDestructTimer shell_quad_timer("count shell quadruplets");

    shell_quad_timer.toggle();

    // check to ensure ao2shell values make sense
    for (auto s : ao2shell) {
        if ( s >= nshell ) {
            std::cerr << "Error in batched cholesky: found bad shell index when calculating below pivot ERIs" << std::endl;
            throw std::runtime_error("Error in batched cholesky: found bad shell index when calculating below pivot ERIs");
        }
    }

    // A vector that tells which columns are the starts of new shell pairs
    // in the before-dense-matrix-cholesky ordering.
    std::vector<short> bdmc_col_is_sp_start(n_total_pivots, 0);
    {
        size_t last_sp = ind_flag;
        for (size_t i = 0; i < n_total_pivots; i++) {
            const size_t p = pivot_gcis_bdmc.at(i) % nao;
            const size_t q = pivot_gcis_bdmc.at(i) / nao;
            const size_t s1 = ao2shell.at(p);
            const size_t s2 = ao2shell.at(q);
            const size_t sp = s1 + s2 * nshell;
            if ( sp != last_sp ) {
                bdmc_col_is_sp_start.at(i) = 1;
                last_sp = sp;
            }
        }
    }

    // get a read-only reference to the first batch's data
    const BatchData & first_bd = bdv.at(0);

    // counts of how many shell quadruplets each batch needs ERIs for
    std::vector<size_t> counts_per_batch(bdv.size(), 0);

    // Batch by batch, figure out how many shell quadruplets still need ERIs calculated.
    #pragma omp parallel for
    for (size_t f = 0; f < bdv.size(); f++) {

        // get a pointer to the batch data object
        BatchData * const bd = &bdv.at(f);

        // loop over batch's pivots
        for (size_t bcol = 0; bcol < bd->npiv; bcol++) {

            // get the global compound index for the pivot
            const size_t bcol_gci = bd->pivot_gcis->at(bcol);

            // Get the column in the pivot block that this pivot corresponded to
            // before the dense Cholesky factorization reordering.
            const size_t old_col = gci_to_pbrow_bdmc.at(bcol_gci);
            if ( old_col == ind_flag ) {
                #pragma omp critical
                {
                    std::cerr << "Error in batched cholesky: saw a non-pivot col when finding shell quadruplets" << std::endl;
                    throw std::runtime_error("Error in batched cholesky: saw a non-pivot col when finding shell quadruplets");
                }
            }

            // we only need to process a shell pair for the first column related to it
            if ( bdmc_col_is_sp_start.at(old_col) == 0 ) continue;

            // loop over significant AO pairs that were not in this batch's ERI storage
            size_t last_sp = ind_flag;
            for (size_t a = bd->nsig_aop; a < n_final_rows; a++) {

                // get the global compound index for this row
                const size_t row_gci = first_bd.sig_ao_gcis->at(a);

                // get the shell pair that this row corresponds to
                const size_t row_p = row_gci % nao;
                const size_t row_q = row_gci / nao;
                const size_t row_s3 = ao2shell.at(row_p);
                const size_t row_s4 = ao2shell.at(row_q);
                const size_t row_sp = row_s3 + row_s4 * nshell;

                // we only need to process a shell pair for the first row related to it
                if ( row_sp == last_sp ) continue;
                last_sp = row_sp;
                counts_per_batch.at(f)++;

            }

        }

    }

    // get the total number shell quadruplets to be evaluated
    const size_t n_quads = std::accumulate(counts_per_batch.begin(), counts_per_batch.end(), size_t(0));

    shell_quad_timer.toggle();
    eri_timer.toggle();

    // get a reference to the final cholesky factor storage
    std::vector<double> & final_chol_block = *storage_for_L;

    // Threads share the work of evaluating the remaining ERIs.
    #pragma omp parallel
    {

        // some setup to help figure out which quadruplets to evaluate
        auto cpb_itr = counts_per_batch.begin();
        size_t batch_start = 0;
        size_t batch_end = *cpb_itr;
        size_t count = 0;

        // get the range of quadruplets this thread is responsible for
        const int tid = omp_get_thread_num();
        const int nthread = omp_get_num_threads();
        auto tss = sgchol::thread_start_stop(n_quads, tid, nthread);

        // loop through the batches, evaluating the quadruplets that this thread is responsible for
        for (size_t f = 0; f < bdv.size(); f++) {

            // if this thread has done all the quadruplets it is responsible for, skip the rest
            if ( count == tss.second ) break;

            // problem if we counted past the end of this thread's responsibility
            if ( count > tss.second ) {
                #pragma omp critical
                {
                    std::cerr << "Error in batched cholesky: counted past the end of this thread's responsibility" << std::endl;
                    throw std::runtime_error("Error in batched cholesky: counted past the end of this thread's responsibility");
                }
            }

            // if this thread isn't responsible for any quadruplets from this batch, skip it
            if ( batch_end <= tss.first ) {
                count += *cpb_itr++;
                batch_start = batch_end;
                batch_end += *cpb_itr;
                continue;
            }

            // get a pointer to the batch data object
            BatchData * const bd = &bdv.at(f);

            // loop over batch's pivots
            for (size_t bcol = 0; bcol < bd->npiv && count < tss.second; bcol++) {

                // get the global compound index for the pivot
                const size_t bcol_gci = bd->pivot_gcis->at(bcol);

                // Get the column in the pivot block that this pivot corresponded to
                // before the dense Cholesky factorization reordering.
                const size_t old_col = gci_to_pbrow_bdmc.at(bcol_gci);
                if ( old_col == ind_flag ) {
                    #pragma omp critical
                    {
                        std::cerr << "Error in batched cholesky: saw a non-pivot col when finding shell quadruplets" << std::endl;
                        throw std::runtime_error("Error in batched cholesky: saw a non-pivot col when finding shell quadruplets");
                    }
                }

                // we only need to process a shell pair for the first column related to it
                if ( bdmc_col_is_sp_start.at(old_col) == 0 ) continue;

                // get the shell pair that this column corresponds to
                const size_t col_p = bcol_gci % nao;
                const size_t col_q = bcol_gci / nao;
                const size_t s3 = ao2shell.at(col_p);
                const size_t s4 = ao2shell.at(col_q);

                // loop over significant AO pairs that were not in this batch's ERI storage
                size_t last_sp = ind_flag;
                for (size_t a = bd->nsig_aop; a < n_final_rows && count < tss.second; a++) {

                    // get the global compound index for this row
                    const size_t row_gci = first_bd.sig_ao_gcis->at(a);

                    // get the shell pair that this row corresponds to
                    const size_t row_p = row_gci % nao;
                    const size_t row_q = row_gci / nao;
                    const size_t s1 = ao2shell.at(row_p);
                    const size_t s2 = ao2shell.at(row_q);
                    const size_t row_sp = s1 + s2 * nshell;

                    // we only need to process a shell pair for the first row related to it
                    if ( row_sp == last_sp ) continue;
                    last_sp = row_sp;
                    count++;

                    // calculate ERIs
                    if ( s1 < s2 || s3 < s4 ) {
                        #pragma omp critical
                        {
                            std::string m1("Error in batched cholesky: found upper triangular ");
                            std::string m2("shell pair when evaluating final integrals");
                            std::cerr << m1 << m2 << std::endl;
                            throw std::runtime_error(m1 + m2);
                        }
                    }
                    ie->fill_block(s1, s2, s3, s4, *work.at(tid));
                    //             p1, p2, p3, p4
                    const size_t start1 = shell_strts.at(s1);
                    const size_t start2 = shell_strts.at(s2);
                    const size_t start3 = shell_strts.at(s3);
                    const size_t start4 = shell_strts.at(s4);
                    const size_t range1 = shell_stops.at(s1) - start1;
                    const size_t range2 = shell_stops.at(s2) - start2;
                    const size_t range3 = shell_stops.at(s3) - start3;
                    const size_t range4 = shell_stops.at(s4) - start4;
                    const size_t stride1 = 1;
                    const size_t stride2 = stride1 * range1;
                    const size_t stride3 = stride2 * range2;
                    const size_t stride4 = stride3 * range3;
                    for (size_t p4 = 0; p4 < range4; p4++) {
                        const size_t p3start = ( s3 == s4 ? p4 : 0 );
                        for (size_t p3 = p3start; p3 < range3; p3++) {
                            const size_t p3x = start3 + p3;
                            const size_t p4x = start4 + p4;
                            const size_t gci34 = p3x + p4x * nao;
                            const size_t col34 = gci_to_pbrow_admc.at(gci34);
                            if ( col34 == ind_flag ) continue;
                            for (size_t p2 = 0; p2 < range2; p2++) {
                                const size_t p1start = ( s1 == s2 ? p2 : 0 );
                                for (size_t p1 = p1start; p1 < range1; p1++) {
                                    const size_t p1x = start1 + p1;
                                    const size_t p2x = start2 + p2;
                                    const size_t gci12 = p1x + p2x * nao;
                                    const size_t row12 = sig_np_gcis_to_final_row.at(gci12);
                                    if ( row12 != ind_flag ) {
                                        final_chol_block.at(row12 + col34 * n_final_rows)
                                                = work.at(tid)->at(p1 + p2 * stride2 + p3 * stride3 + p4 * stride4);
                                    }
                                }
                            }
                        }
                    }

                } // end loop over row AO pairs

            } // end loop over column AO pairs

        } // end loop over batches

    } // end omp parallel

    eri_timer.toggle();
    verification_timer.toggle();

    // at this point, all of the values of the final cholesky factor matrix should be filled
    if ( std::any_of(final_chol_block.begin(), final_chol_block.end(), [=](double x) { return x == val_flag; }) ) {
        std::cerr << "Error in batched cholesky: final_chol_block not fully filled" << std::endl;
        throw std::runtime_error("Error in batched cholesky: final_chol_block not fully filled");
    }

    verification_timer.toggle();

}

} // end namespace sgchol