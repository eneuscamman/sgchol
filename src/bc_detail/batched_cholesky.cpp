#include <iostream>
#include <iomanip>
#include <numeric>
#include <algorithm>
#include <cmath>
#include <set>
#include <unordered_set>
#include <functional>
#include <exception>
#include <stdexcept>
#include <type_traits>
#include <omp.h>
#include "../batched_cholesky.hpp"
#include "batch_data.hpp"
#include "../utilities.hpp"
#include "../dense_mat_chol.hpp"
#include "../timers.hpp"
#include "../fileio/scratch_handling.hpp"
#include "../blas_interface.hpp"

struct ShellQuadruplets {
    size_t s1, s2, s3, s4;
};

//struct ShellQuadrupletsCmp {
//    bool operator()(const ShellQuadruplets & qa, const ShellQuadruplets & qb) const {
//        if (qa.s1 < qb.s1) return true;
//        if (qa.s1 > qb.s1) return false;
//        if (qa.s2 < qb.s2) return true;
//        if (qa.s2 > qb.s2) return false;
//        if (qa.s3 < qb.s3) return true;
//        if (qa.s3 > qb.s3) return false;
//        if (qa.s4 < qb.s4) return true;
//        return false;
//    }
//};

// compares two quadruplets and returns true if all four indices match, false otherwise
struct ShellQuadrupletsEq {
    bool operator()(const ShellQuadruplets & qa, const ShellQuadruplets & qb) const {
        return (qa.s1 == qb.s1 && qa.s2 == qb.s2 && qa.s3 == qb.s3 && qa.s4 == qb.s4);
    }
};

// simple prime-number-based hashing function for shell quadruplets
struct ShellQuadrupletsHash {
    size_t operator()(const ShellQuadruplets & q) const {
        return 3 * q.s1 + 41 * q.s2 + 607 * q.s3 + 7369 * q.s4;
    }
};

/**
 * @brief Computes the Cholesky decomposition of the two-electron integrals provided by the integral engine.
 * 
 *  The two-electron integrals are also known as the electron repulsion integrals (ERIs).
 *
 *  This batched implementation proceeds in four stages:
 *    1. Examining one batch of AO pairs at a time, determine the AO pairs to use as pivots.
 *    2. The pivots in hand, construct the pivot block of what will become the Cholesky factors.
 *    3. Perform a dense matrix Cholesky decomposition on the pivot block.
 *    4. Fill in the remaining rows of the Cholesky factor matrix.
 *
 *  Much of this algorithm is based on the "FIG. 1" approach in:
 *
 *    Folkestad, Kjonstad, and Koch, J. Chem. Phys. 150, 194112 (2019).
 *    https://doi.org/10.1063/1.5083802
 *
 *  The main difference is that, here, the final evaluation of the Cholesky factors
 *  is performed by BLAS-3 dense matrix Cholesky decomposition in the pivot block
 *  followed by a BLAS-3 follow-up Cholesky outside the pivot block.
 *  This contrasts with Folkestad et al's RI-based approach to the final evaluation
 *  of the Cholesky factors.
 *  The approach here is not necessarily faster, but it should achieve the same
 *  asymptotic scaling and it avoids asking the integral engine for anything other
 *  than two-electron integral evaluations.
 * 
 *  The memory footprint is kept small in two ways.
 *  First, we avoid evaluating ERIs that are not needed to achieve the requested accuracy.
 *  Second, we use disk storage to avoid holding all batches' ERIs in memory at once.
 *  During stage 1, only the ERIs for one batch of AO pairs at a time are held in memory.
 *  Once a batch's pivots are determined, the in-memory ERIs that will be needed later are disked.
 *  In stage 2, the pivot block is constructed by loading from disk one batch at a time.
 *  Stage 4 uses the disked ERIs where it can and calculates other ERIs as needed.
 * 
 * @param engine A pointer to the integral engine that evaluates ERIs.
 * @param tol Cholesky-approximated two-electron integral values should be accurate to within tol.
 * @param verbose Whether to print more details.
 * @param use_disk Whether to use disk storage for saved ERIs.
 * @return An object containing the Cholesky factorization of the two-electron integrals.
 */
sgchol::BatchedResult sgchol::batched_chol(sgchol::IntEngineBase * engine, const double tol, const bool verbose, const bool use_disk) {

    return sgchol::batched_chol_new(engine, tol, verbose, use_disk);

    // prepare timers
    sgchol::PrintOnDestructTimer total_timer("total time for sgchol::batched_chol");
    total_timer.toggle();
    sgchol::PrintOnDestructTimer outside_pivot_bookkeeping_timer("outside-of-pivot bookkeeping");
    sgchol::PrintOnDestructTimer bp_chol_timer(  "below pivot Cholesky");
    sgchol::PrintOnDestructTimer dmat_chol_timer("pivot block Cholesky");
    sgchol::PrintOnDestructTimer npiv_blk_fill_timer("fill saved into non-pivot block");
    sgchol::PrintOnDestructTimer piv_blk_fill_timer( "fill saved into     pivot block");
    sgchol::PrintOnDestructTimer select_piv_timer("select pivots");
    sgchol::PrintOnDestructTimer this_batch_subtract_timer("subtract     this batch factors");
    sgchol::PrintOnDestructTimer prev_batch_subtract_timer("subtract previous batch factors");
    sgchol::PrintOnDestructTimer batch_bookkeeping_timer("batch bookkeeping");
    sgchol::PrintOnDestructTimer rem_eri_timer(  "evaluate remaining ERIs");
    sgchol::PrintOnDestructTimer batch_eri_timer("evaluate batch     ERIs");
    sgchol::PrintOnDestructTimer diag_eri_timer( "evaluate diagonal  ERIs");
    sgchol::PrintOnDestructTimer erifacalloc_timer("ERI and factor allocation");
    sgchol::PrintOnDestructTimer misc_timer("miscellaneous setup");
    sgchol::PrintOnDestructTimer eridisk_timer("ERI disking");
    sgchol::PrintOnDestructTimer scratch_prep_timer("scratch directory prep");

    // prepare the scratch directory (note this deletes all files in the existing scratch directory)
    scratch_prep_timer.toggle();
    sgchol::prepare_scratch_dir();
    scratch_prep_timer.toggle();

    // check that the tolerance is positive
    misc_timer.toggle();
    if (tol <= 0.0) {
        std::cerr << "Error in batched_chol: tol must be positive" << std::endl;
        throw std::runtime_error("Error in batched_chol: tol must be positive");
    }

    std::cout << std::endl;
    std::cout << "Performing batched Cholesky decomposition of the ERIs." << std::endl;
    std::cout << "Requested tolerance is " << std::scientific << std::setprecision(4) << tol << std::endl;
    std::cout << std::endl;
    
    // perform engine initialization for each thread
    engine->initialize_for_all_threads();
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthread = omp_get_num_threads();
        if (verbose && tid == 0) {
            std::cout << "Using " << nthread << " threads" << std::endl << std::endl;
        }
    }

    // get number of AOs
    const size_t nao = engine->nao();

    // get number of shells
    const size_t nshell = engine->nshell();

    // get the dimension of the two electron integral "matrix"
    const size_t n = nao * nao;
    if (verbose) {
        std::cout << "Dimension of the ERI \"matrix\" is " << n << std::endl << std::endl;
    }

    // get the AO indices at which each shell starts and stops
    std::vector<size_t> shell_strts, shell_stops;
    engine->get_shell_starts_and_stops(shell_strts, shell_stops);
    if (verbose) {
        std::cout << "Shell Number     AO start    AO end" << std::endl;
        for (size_t i = 0; i < shell_strts.size(); i++) {
            std::cout << std::setw(10) << i << "       "
                      << std::setw(6) << shell_strts.at(i) << "      "
                      << std::setw(5) << shell_stops.at(i) << std::endl;
        }
        std::cout << std::endl;
    }

    // get a vector that maps AO indices to their shells
    const auto ao2shell = engine->get_ao_to_shell_map();

    // have each thread set up a workspace vector
    std::vector<std::shared_ptr<std::vector<double> > > work;
    std::vector<std::shared_ptr<std::vector<size_t> > > workst;
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthread = omp_get_num_threads();
        if (tid == 0) {
            work.resize(nthread);
            workst.resize(nthread);
        }
        #pragma omp barrier
        work.at(tid).reset( new std::vector<double>() );
        workst.at(tid).reset( new std::vector<size_t>() );
    }

    /***************************************************************************************************/
    /***************************************************************************************************/
    /************************** STEP 1: DETERMINE THE PIVOTS TO USE ************************************/
    /***************************************************************************************************/
    /***************************************************************************************************/

    // get a vector that will track the diagonal values for the "lower triangle" shell pairs
    std::vector<ShellPairInfo> shell_pair_diags;
    for (size_t j = 0, ao_pos = 0; j < nshell; j++) {
        for (size_t i = j; i < nshell; i++) {
            shell_pair_diags.push_back(ShellPairInfo(i, j, ao_pos, shell_strts, shell_stops));
            ao_pos += shell_pair_diags.back().naop();
        }
    }
    misc_timer.toggle();
    
    // initialize the diagonal values
    diag_eri_timer.toggle();
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthread = omp_get_num_threads();
        auto tss = sgchol::thread_start_stop(shell_pair_diags.size(), tid, nthread);
        for (size_t i = tss.first; i < tss.second; i++) {
            shell_pair_diags.at(i).fill_diag_lt(engine, *work.at(tid));
        }
    }
    diag_eri_timer.toggle();

    // initialize the total number of pivots found across all batches
    size_t n_total_pivots = 0;

    // prepare a vector that will hold data for each batch
    std::vector<sgchol::BatchData> bdv;
    
    // prepare one batch of pivots at a time
    double biggest_original_diag;
    while ( bdv.empty() ? true : bdv.back().nsig_shp > 0 ) {

        batch_bookkeeping_timer.toggle();

        // set the batch number
        const size_t batch_num = bdv.size();

        // make sure the previous batch has at least as many significant pairs as active pairs
        if ( !bdv.empty() ) {
            bdv.back().check_active_vs_significant();
        }

        // Get the number of active and significant shell pairs in the previous batch.
        // Note that, if this is the first batch, then the "previous batch"
        // is considered to have had no active pairs but had all pairs marked as significant.
        const size_t prev_nact_shp = ( bdv.empty() ?                       0 : bdv.back().nact_shp );
        const size_t prev_nsig_shp = ( bdv.empty() ? shell_pair_diags.size() : bdv.back().nsig_shp );

        // create an object to hold the current batch's data
        sgchol::BatchData currbd;

        // get the start and end of the range of shell pairs to sort
        auto sort_start = shell_pair_diags.begin() + prev_nact_shp;
        auto sort_end   = shell_pair_diags.begin() + prev_nsig_shp;

        // Create a copy of the part of the shell pair vector that still has significant diagonals.
        // Note that we create a copy because, if we are done, we don't want the sort to
        // upset the ordering we already have.
        std::vector<ShellPairInfo> still_significant(sort_start, sort_end);
        
        // Sort the still-significant shell pairs and extract the largest diagonal.
        std::sort(still_significant.begin(), still_significant.end(), grtr_sp_diags);
        const double biggest_diag_at_start_of_batch
                = ( still_significant.size() > 0 ? still_significant.begin()->max_diag_val : 0.0 );
        if ( bdv.empty() ) {
            biggest_original_diag = biggest_diag_at_start_of_batch;
        }

        // If the biggest diagonal is below threshold, we're done finding pivots.
        batch_bookkeeping_timer.toggle();
        if ( biggest_diag_at_start_of_batch < tol ) break;
        batch_bookkeeping_timer.toggle();
        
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
            auto old_start = shell_pair_diags.begin();
            auto old_end   = sort_end;
            std::vector<ShellPairInfo> new_order(old_start, old_end);
            auto new_ptr = new_order.begin();
            // remaining significant shell pairs
            for (auto old_ptr = sig_start; old_ptr != sig_end; old_ptr++) {
                *new_ptr++ = *old_ptr;
            }
            // shell pairs active in the previous batch
            old_start = shell_pair_diags.begin();
            old_end = old_start + prev_nact_shp;
            for (auto old_ptr = old_start; old_ptr != old_end; old_ptr++) {
                *new_ptr++ = *old_ptr;
            }
            // newly insignificant shell pairs
            for (auto old_ptr = sig_end; old_ptr != sort_end; old_ptr++) {
                *new_ptr++ = *old_ptr;
            }
            if ( new_ptr != new_order.end() ) {
                std::cerr << "Error in batched_chol: new_ptr != new_order.end()" << std::endl;
                throw std::runtime_error("Error in batched_chol: new_ptr != new_order.end()");
            }
            // count the number of shell pairs and AO pairs being reordered
            n_sp_reordered = new_order.size();
            n_ao_reordered = std::accumulate(new_order.begin(), new_order.end(), size_t(0),
                                            [](size_t sum, const ShellPairInfo & spi)
                                            { return sum + spi.naop(); }
                                        );
            // now update the order
            std::copy(new_order.begin(), new_order.end(), shell_pair_diags.begin());
        }

        // get a vector that tells us how to reorder the data stored for previous batches
        std::vector<size_t> order_guide;
        {
            const size_t flagval = n_ao_reordered + 4;
            order_guide.assign(n_ao_reordered, flagval);
            size_t x = 0;
            for (auto spi = shell_pair_diags.begin(); spi != shell_pair_diags.begin() + n_sp_reordered; spi++) {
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
                    std::cerr << "Error in batched_chol: x != n_ao_reordered" << std::endl;
                    throw std::runtime_error("Error in batched_chol: x != n_ao_reordered");
                }
            }
            for (auto check = order_guide.begin(); check != order_guide.end(); check++) {
                if ( *check == flagval ) {
                    #pragma omp critical
                    {
                        std::cerr << "Error in batched_chol: found a flag value in order_guide" << std::endl;
                        throw std::runtime_error("Error in batched_chol: found a flag value in order_guide");
                    }
                }
            }
        }

        // reorder the storage in previous batches to match the new shell pair order
        # pragma omp parallel for
        for (size_t f = 0; f < bdv.size(); f++) {
            const int tid = omp_get_thread_num();
            bdv.at(f).reorder(n_ao_reordered, order_guide, *work.at(tid), *workst.at(tid));
        }

        // update the shell pairs' AO pair starting positions to match the new shell pair order
        {
            size_t x = 0;
            for (size_t i = 0; i < n_sp_reordered; i++) {
                shell_pair_diags.at(i).aop_start = x;
                x += shell_pair_diags.at(i).naop();
            }
            if (x != n_ao_reordered) {
                std::cerr << "Error in batched_chol: wrong final x value when updating AO start positions" << std::endl;
                throw std::runtime_error("Error in batched_chol: wrong final x value when updating AO start positions");
            }
        }

        // set the suggested minimum batch size
        const size_t suggestion = 32;

        // Get the number of shell pairs and AO pairs to process in this batch.
        currbd.get_active_pairs(suggestion, shell_pair_diags);
        batch_bookkeeping_timer.toggle();

        // allocate space for the Cholesky factors and saved ERIs
        erifacalloc_timer.toggle();
        currbd.allocate_space();
        erifacalloc_timer.toggle();

        // evaluate the two-electron integrals for this batch
        batch_eri_timer.toggle();
        #pragma omp parallel for
        for (size_t isig = 0; isig < currbd.nsig_shp; isig++) {
            for (size_t jact = 0; jact < currbd.nact_shp; jact++) {
                const int tid = omp_get_thread_num();
                const size_t s1 = shell_pair_diags.at(isig).s1;
                const size_t s2 = shell_pair_diags.at(isig).s2;
                const size_t s3 = shell_pair_diags.at(jact).s1;
                const size_t s4 = shell_pair_diags.at(jact).s2;
                if ( s1 < s2 || s3 < s4 ) {
                    #pragma omp critical
                    {
                        std::string m1("Error in batched_chol: found upper triangular shell pair ");
                        std::string m2("when evaluating batch's integrals");
                        std::cerr << m1 << m2 << std::endl;
                        throw std::runtime_error(m1 + m2);
                    }
                }
                engine->fill_block(s1, s2, s3, s4, *work.at(tid));
                //                 p1, p2, p3, p4
                const size_t range1 = shell_pair_diags.at(isig).range1;
                const size_t range2 = shell_pair_diags.at(isig).range2;
                const size_t range3 = shell_pair_diags.at(jact).range1;
                const size_t range4 = shell_pair_diags.at(jact).range2;
                const size_t stride1 = 1;
                const size_t stride2 = stride1 * range1;
                const size_t stride3 = stride2 * range2;
                const size_t stride4 = stride3 * range3;
                const size_t start12 = shell_pair_diags.at(isig).aop_start;
                const size_t start34 = shell_pair_diags.at(jact).aop_start;
                for (size_t p4 = 0; p4 < range4; p4++) {
                    const size_t p3start = ( s3 == s4 ? p4 : 0 );
                    for (size_t p3 = p3start; p3 < range3; p3++) {
                        const size_t p34f = currbd.nsig_aop * ( start34 + ( s3 == s4 ? cmpd_p_le_q_lt_n(p4, p3, range3)
                                                                                     : p3 + p4*range3 ) );
                        const size_t p34w = p3 * stride3 + p4 * stride4;
                        for (size_t p2 = 0; p2 < range2; p2++) {
                            const size_t p1start = ( s1 == s2 ? p2 : 0 );
                            for (size_t p1 = p1start; p1 < range1; p1++) {
                                const size_t p12f = start12 + ( s1 == s2 ? cmpd_p_le_q_lt_n(p2, p1, range1)
                                                                         : p1 + p2*range1 );
                                const size_t p12w = p1 * stride1 + p2 * stride2;
                                const size_t pos = p12f + p34f;
                                const double val = work.at(tid)->at(p12w + p34w);
                                currbd.cfs->at(pos) = val;
                                currbd.saved_eris->at(pos) = val;
                            }
                        }
                    }
                }
            }
        }
        batch_eri_timer.toggle();

        // subtract off the effect of the previous batches' Cholesky factors
        prev_batch_subtract_timer.toggle();
        for (size_t f = 0; f < bdv.size(); f++) {

            // non BLAS version using loops (wee keep it here for reference)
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
        prev_batch_subtract_timer.toggle();

        // get function to find the next AO pair to use as a pivot and its corresponding diagonal value
        select_piv_timer.toggle();
        auto get_next = [&](size_t & pivot_ibi, size_t & sh_pair, double & val, size_t & pivot_gci) {
            pivot_ibi = 0;
            sh_pair = 0;
            val = -1.0;
            size_t p = nao + 4;
            size_t q = nao + 4;
            std::vector<size_t> pval_vec, qval_vec;
            for (size_t i = 0, c = 0; i < currbd.nact_shp; i++) {
                shell_pair_diags.at(i).get_p_and_q_vals(pval_vec, qval_vec);
                for (size_t j = 0; j < shell_pair_diags.at(i).naop(); j++, c++) {
                    const double diag_val = shell_pair_diags.at(i).diag_vals->at(j);
                    //std::cout << "checking gci " << std::setw(6) << ( pval_vec.at(j) + nao * qval_vec.at(j) )
                    //          << "    diag_val = " << std::scientific << std::setprecision(8) << diag_val
                    //          << std::endl;
                    if (diag_val > val) {
                        pivot_ibi = c;
                        sh_pair = i;
                        val = diag_val;
                        p = pval_vec.at(j);
                        q = qval_vec.at(j);
                    }
                }
            }
            if ( p == nao + 4 ) {
                std::cerr << "Error in batched_chol: get_next saw flag value p == nao + 4" << std::endl;
                throw std::runtime_error("Error in batched_chol: get_next saw flag value p == nao + 4");
            }
            if ( shell_pair_diags.at(sh_pair).s1 < shell_pair_diags.at(sh_pair).s2 ) {
                std::cerr << "Error in batched_chol: get_next found upper triangular shell pair" << std::endl;
                throw std::runtime_error("Error in batched_chol: get_next found upper triangular shell pair");
            }
            if ( p < q ) {
                std::cerr << "Error in batched_chol: get_next found p < q" << std::endl;
                throw std::runtime_error("Error in batched_chol: get_next found p < q");
            }
            pivot_gci = p + nao * q;
        };

        // select pivots from the AO pairs in this batch
        std::vector<size_t> batch_pivots;
        std::set<size_t> batch_pivot_set;
        {
            
            // determine the first pivot to use
            size_t next_pivot_ibi, next_shell_pair, next_pivot_gci;
            double next_diag_val;
            get_next(next_pivot_ibi, next_shell_pair, next_diag_val, next_pivot_gci);
            select_piv_timer.toggle();

            // keep adding pivots until the batch's diagonal values are all less than tol
            while ( next_diag_val >= tol && batch_pivots.size() < currbd.nact_aop ) {

                // count this pivot
                select_piv_timer.toggle();
                n_total_pivots++;
                currbd.record_next_pivot(next_pivot_gci, next_pivot_ibi);

                // print info if requested
                if (verbose) {
                    std::cout << "adding pivot " << std::setw(6) << n_total_pivots
                            << ".    p = " << std::setw(4) << (next_pivot_gci % nao)
                            <<  "    q = " << std::setw(4) << (next_pivot_gci / nao)
                            << " diagonal = " << std::scientific << std::setprecision(4) << next_diag_val << std::endl;
                }
                select_piv_timer.toggle();

                // We've already accounted for the effect of previous batches' Cholesky factors,
                // but we still need to subtract off the effects for the previous factors in this batch.
                this_batch_subtract_timer.toggle();
                const size_t j = next_pivot_ibi;
                for (auto bp = batch_pivots.begin(); bp != batch_pivots.end(); bp++) {
                    
                    // non BLAS version using loops (wee keep it here for reference)
                    //for (size_t i = 0; i < currbd.nsig_aop; i++) {
                    //    currbd.cfs->at(i + j * currbd.nsig_aop)
                    //      -=   currbd.cfs->at(i + (*bp) * currbd.nsig_aop)
                    //         * currbd.cfs->at(j + (*bp) * currbd.nsig_aop);
                    //}

                    // BLAS equivalent of commented out loops
                    sgchol::blas::daxpy(currbd.nsig_aop, -1.0 * currbd.cfs->at(j + (*bp) * currbd.nsig_aop),
                                        currbd.cfs->data() + (*bp) * currbd.nsig_aop, 1,
                                        currbd.cfs->data() +     j * currbd.nsig_aop, 1);

                }
                this_batch_subtract_timer.toggle();

                // divide by the sqrt of the diagonal value
                select_piv_timer.toggle();
                const double sqrt_diag_val = std::sqrt(next_diag_val);
                sgchol::blas::dscal(currbd.nsig_aop, 1.0 / sqrt_diag_val, currbd.cfs->data() + j * currbd.nsig_aop, 1);
                //for (size_t i = 0; i < currbd.nsig_aop; i++) {
                //    currbd.cfs->at(i + j * currbd.nsig_aop) /= sqrt_diag_val;
                //}

                // record which ao pair was selected as the pivot
                batch_pivots.push_back(j);
                batch_pivot_set.insert(j);
                if ( batch_pivots.size() != batch_pivot_set.size() ) {
                    std::cerr << "Error in batched_chol: repeated pivot" << std::endl;
                    throw std::runtime_error("Error in batched_chol: repeated pivot");
                }

                // update diagonals for all significant shell pairs
                size_t c = 0;
                size_t i = 0;
                for ( ; i < currbd.nact_shp; i++) { // first do the active shell pairs
                    double & mdv = shell_pair_diags.at(i).max_diag_val;
                    mdv = -1.0;
                    for (size_t k = 0; k < shell_pair_diags.at(i).naop(); k++, c++) {
                        if ( batch_pivot_set.count(c) == 0 ) {
                            shell_pair_diags.at(i).diag_vals->at(k)
                              -= std::pow(currbd.cfs->at(c + j * currbd.nsig_aop), 2.0);
                        } else {
                            shell_pair_diags.at(i).diag_vals->at(k) = 0.0;
                        }
                        mdv = std::max(mdv, shell_pair_diags.at(i).diag_vals->at(k));
                    }
                }
                for ( ; i < currbd.nsig_shp; i++) { // then do the rest of the significant shell pairs
                    double & mdv = shell_pair_diags.at(i).max_diag_val;
                    mdv = -1.0;
                    for (size_t k = 0; k < shell_pair_diags.at(i).naop(); k++, c++) {
                        shell_pair_diags.at(i).diag_vals->at(k)
                            -= std::pow(currbd.cfs->at(c + j * currbd.nsig_aop), 2.0);
                        mdv = std::max(mdv, shell_pair_diags.at(i).diag_vals->at(k));
                    }
                }
                if ( c != currbd.nsig_aop ) {
                    std::cerr << "Error in batched_chol: bad count when updating diagonals" << std::endl;
                    throw std::runtime_error("Error in batched_chol: bad count when updating diagonals");
                }

                // determine the next pivot to use
                get_next(next_pivot_ibi, next_shell_pair, next_diag_val, next_pivot_gci);
                select_piv_timer.toggle();

            }

        }

        // now that we know which pivots are in this batch, shrink the batch's storage to the minimum needed
        erifacalloc_timer.toggle();
        currbd.trim(nao, ao2shell);
        erifacalloc_timer.toggle();

        // we don't need the saved ERIs until later, so put them on disk
        eridisk_timer.toggle();
        currbd.send_saved_eris_to_disk(batch_num);
        eridisk_timer.toggle();

        // save this batch's data
        batch_bookkeeping_timer.toggle();
        bdv.push_back(currbd);
        batch_bookkeeping_timer.toggle();

    }

    // The cholesky factors built while finding the pivots are no longer needed.  Deallocate them.
    erifacalloc_timer.toggle();
    for (auto bd = bdv.begin(); bd != bdv.end(); bd++) {
        bd->cfs.reset();
    }
    erifacalloc_timer.toggle();

    /***************************************************************************************************/
    /***************************************************************************************************/
    /************************* STEP 2: FILL IN THE PIVOT x PIVOT ERIs **********************************/
    /***************************************************************************************************/
    /***************************************************************************************************/
    /*
    *   In this step, we will use the saved ERIs and calculate new ERIs as needed in order to
    *   fill in the diagonal block of the overall ERI matrix that corresponds to the pivots.
    *
    */

    // ensure the total number of pivots matches those stored in batches
    piv_blk_fill_timer.toggle();
    verify_total_pivot_number(n_total_pivots, bdv);
    if ( n_total_pivots == 0 ) {
        std::cerr << "Error in batched_chol: n_total_pivots was zero" << std::endl;
        throw std::runtime_error("Error in batched_chol: n_total_pivots was zero");
    }

    // get storage for the pivot block
    std::shared_ptr<std::vector<double> > storage_for_L;
    storage_for_L.reset( new std::vector<double>(n_total_pivots * n_total_pivots, 0.0) );
    std::vector<double> & pivot_block = *storage_for_L;

    // set the ordering we will use for the pivots in terms of their global compound indices
    std::vector<size_t> gcis_in_order(n_total_pivots);
    std::set<size_t> set_of_pivot_gcis;
    {
        size_t i = 0;
        for (auto bd = bdv.begin(); bd != bdv.end(); bd++) {
            bd->pivot_ind_to_pivot_block_col.reset( new std::vector<size_t>() );
            for (auto p = bd->pivot_gcis->begin(); p != bd->pivot_gcis->end(); p++, i++) {
                gcis_in_order.at(i) = *p;
                set_of_pivot_gcis.insert(*p);
                bd->pivot_ind_to_pivot_block_col->push_back(i);
            }
        }
        if ( i != gcis_in_order.size() ) {
            std::cerr << "Error in batched_chol: counting issue when ordering all pivot gcis" << std::endl;
            throw std::runtime_error("Error in batched_chol: counting issue when ordering all pivot gcis");
        }
        if ( set_of_pivot_gcis.size() != gcis_in_order.size() ) {
            std::cerr << "Error in batched_chol: repeated pivot in full set of pivot gcis" << std::endl;
            throw std::runtime_error("Error in batched_chol: repeated pivot in full set of pivot gcis");
        }
    }

    // set a flag value that will be used to signal that a gci is not part of a given group of indices
    const size_t gci_flag = n + 4;

    // Construct a vector that maps from global compound index values to rows in the pivot block.
    // The mapping returns the flag value for gcis that are not part of the pivot block.
    // (Note that, while this is the row order now, it will change after the dense cholesky factorization below.)
    std::vector<size_t> gci_to_pivot_block_row(n, gci_flag);
    for (size_t i = 0; i < gcis_in_order.size(); i++) {
        gci_to_pivot_block_row.at(gcis_in_order.at(i)) = i;
    }

    // Fill the pivot block matrix by loading already-calculated ERIs from each batch.
    {
        
        // set up a vector to track which elements of the pivot block have been filled
        std::vector<short> check(n_total_pivots * n_total_pivots, 0);
        piv_blk_fill_timer.toggle();

        // copy the saved ERIs into the pivot block one batch at a time
        for (size_t i = 0; i < bdv.size(); i++) {

            // load this batch's saved ERIs from disk
            eridisk_timer.toggle();
            bdv.at(i).load_saved_eris_from_disk(i);
            eridisk_timer.toggle();

            // fill saved ERIs into the pivot block
            piv_blk_fill_timer.toggle();
            sgchol::BatchData * const bd = &bdv.at(i);
            for (size_t j = 0; j < bd->npiv; j++) {
                const size_t jpos_in_pivot_block = bd->pivot_ind_to_pivot_block_col->at(j);
                // perhaps could thread this loop
                for (size_t k = 0; k < bd->nsig_aop; k++) {
                    const size_t kpos_in_pivot_block = gci_to_pivot_block_row.at(bd->eri_row_gcis->at(k));
                    if ( kpos_in_pivot_block != gci_flag ) {
                        const double val = bd->saved_eris->at(k + j * bd->nsig_aop);
                        const size_t pos = kpos_in_pivot_block + jpos_in_pivot_block * n_total_pivots;
                        pivot_block.at(pos) = val;
                        check.at(pos) = 1;
                    }
                }
            }
            piv_blk_fill_timer.toggle();

            // deallocate the batch's saved ERIs (we'll load them from disk again when we need them)
            eridisk_timer.toggle();
            bd->saved_eris.reset();
            eridisk_timer.toggle();

        }

        // use the matrix symmetry to fill in the rest of the pivot block
        piv_blk_fill_timer.toggle();
        for (size_t j = 0; j < n_total_pivots; j++) {
            for (size_t i = 0; i < j; i++) {
                const size_t ij = i + j * n_total_pivots;
                const size_t ji = j + i * n_total_pivots;
                if ( check.at(ij) ) {
                    pivot_block.at(ji) = pivot_block.at(ij);
                    check.at(ji) = 1;
                } else if ( check.at(ji) ) {
                    pivot_block.at(ij) = pivot_block.at(ji);
                    check.at(ij) = 1;
                }
            }
        }

        // verify that the pivot block is filled
        if ( std::any_of(check.begin(), check.end(), [](short x) { return x == 0; }) ) {
            std::cerr << "Error in batched_chol: pivot block not fully filled" << std::endl;
            throw std::runtime_error("Error in batched_chol: pivot block not fully filled");
        }
        piv_blk_fill_timer.toggle();

    }

    /***************************************************************************************************/
    /***************************************************************************************************/
    /************************* STEP 3: DENSE CHOLESKY IN PIVOT BLOCK ***********************************/
    /***************************************************************************************************/
    /***************************************************************************************************/
    /*
    *   In this step, we perform a dense Cholesky factorization of the pivot block.
    *   Afterwards, the columns of the pivot block will have been reordered so that
    *   they appear in descending order of magnitude.  For example, the largest value
    *   in column 0 will be larger than the largest value in column 1, etc.
    */

    dmat_chol_timer.toggle();

    // Get a vector ready that will map from the indices of the newly reordered
    // pivot block columns to those columns' original indices.
    std::vector<size_t> pivot_block_newci_to_oldci;

    // Prepare a vector that will hold the largest value in each column of the resulting 
    // matrix of cholesky factors.
    std::vector<double> largest_in_col;

    // Perform dense cholesky factorization of the pivot block
    // with a lower tolerance to encourage all pivots to be used.
    // This reorders the rows and columns.
    const size_t n_piv_used = sgchol::dense_matrix_cholesky(n_total_pivots, pivot_block,
                                                            pivot_block_newci_to_oldci, largest_in_col, 1.0e-15 * tol, true);

    // ensure that the largest in column values work as expected
    for (size_t j = 0; j < n_total_pivots; j++) {
        for (size_t i = 0; i < n_total_pivots; i++) {
            if ( std::abs( pivot_block.at(i + j * n_total_pivots) ) > largest_in_col.at(j) ) {
                std::cerr << "Error in batched_chol: col " << j << " of pivot_block had incorrect largest-in-col value" << std::endl;
                throw std::runtime_error("Error in batched_chol: bad largest-in-col value in pivot_block");
            }
        }
        if ( j > 0 && largest_in_col.at(j) > largest_in_col.at(j-1) ) {
            std::cerr << "Error in batched_chol: largest_in_col not in descending order" << std::endl;
            throw std::runtime_error("Error in batched_chol: largest_in_col not in descending order");
        }
    }

    if (verbose) {
        std::cout << "\nDense Cholesky factorization complete." << std::endl
                  << "   matrix dimension: " << std::setw(6) << n_total_pivots << std::endl
                  << "   pivots used:      " << std::setw(6) << n_piv_used << std::endl;
    }

    dmat_chol_timer.toggle();

    /***************************************************************************************************/
    /***************************************************************************************************/
    /********************** STEP 4: FINALIZE FACTORS OUTSIDE PIVOT BLOCK *******************************/
    /***************************************************************************************************/
    /***************************************************************************************************/
    /*
    *   In this step, we fill the part of the final Cholesky factor matrix that is
    *   outside the pivot block by loading previously saved ERIs from disk and
    *   calculating ERIs that have not yet been evaluated.
    *   We then follow the pattern of Cholesky factor calculation that occured
    *   in the pivot block to finalize the values outside the pivot block.
    */

    // get the number of rows in the final Cholesky factor matrix
    outside_pivot_bookkeeping_timer.toggle();
    const size_t n_final_rows = bdv.at(0).nsig_aop;
    if ( n_final_rows < n_total_pivots ) {
        std::cerr << "Error in batched_chol: n_final_rows < n_total_pivots" << std::endl;
        throw std::runtime_error("Error in batched_chol: n_final_rows < n_total_pivots");
    }
    outside_pivot_bookkeeping_timer.toggle();

    // enlarge the pivot block to fit the final Cholesky factor matrix
    erifacalloc_timer.toggle();
    const double val_flag = biggest_original_diag * 100.0 + 100.0;
    std::vector<double> & final_chol_block = pivot_block;
    final_chol_block.resize(n_final_rows * n_total_pivots, val_flag);
    erifacalloc_timer.toggle();

    outside_pivot_bookkeeping_timer.toggle();

    // move the pivot block values into their correct positions in the expanded array
    for (size_t j = n_total_pivots-1; j > 0; j--) {
        for (size_t i = n_total_pivots-1; true; i--) {
            final_chol_block.at(i + j * n_final_rows) = pivot_block.at(i + j * n_total_pivots);
            pivot_block.at(i + j * n_total_pivots) = val_flag;
            if ( i == 0 ) break;
        }
    }
    
    // get a read-only reference to the first batch's data
    const BatchData & first_bd = bdv.at(0);

    // Construct a vector that maps from the old pivot block column indices to
    // the new pivot block column indices that resulted from the dense matrix Cholesky factorization.
    std::vector<size_t> pivot_block_oldci_to_newci(n_total_pivots);
    for (size_t new_i = 0; new_i < n_total_pivots; new_i++) {
        pivot_block_oldci_to_newci.at(pivot_block_newci_to_oldci.at(new_i)) = new_i;
    }

    // Construct a vector that maps from global compound indices to their
    // columns in the final Cholesky factor matrix.
    // The mapping returns the flag value for gcis that are not pivots.
    std::vector<size_t> piv_gcis_to_final_col(n, gci_flag);
    for (size_t gci = 0; gci < n; gci++) {
        const size_t old_row = gci_to_pivot_block_row.at(gci);
        if ( old_row != gci_flag ) {
            piv_gcis_to_final_col.at(gci) = pivot_block_oldci_to_newci.at(old_row);
        }
    }

    // Construct a vector that maps from significant, non-pivot gci values to
    // their rows in the final Cholesky factor matrix.
    // The mapping returns the flag value for gcis that are not significant
    // and for gcis that are pivots.
    //
    // Construct a similar vector that maps from significant, non-pivot
    // in-batch indices to their rows in the final Cholesky factor matrix.
    // It maps pivots to the flag value.
    std::vector<size_t> sig_np_gcis_to_final_row(n, gci_flag);
    //std::vector<size_t> sig_np_ibis_to_final_row(first_bd.nsig_aop, gci_flag);
    {
        size_t k = n_total_pivots;
        for (size_t i = 0; i < first_bd.nsig_aop; i++) {
            const size_t gci = first_bd.sig_ao_gcis->at(i);
            if ( gci_to_pivot_block_row.at(gci) == gci_flag ) {
                //sig_np_ibis_to_final_row.at(i)   = k;
                sig_np_gcis_to_final_row.at(gci) = k++;
            }
        }
        if ( k != n_final_rows ) {
            std::cerr << "Error in batched_chol: bad count when building sig_np_gcis_to_final_row" << std::endl;
            throw std::runtime_error("Error in batched_chol: bad count when building sig_np_gcis_to_final_row");
        }
    }
    if (std::count(sig_np_gcis_to_final_row.begin(), sig_np_gcis_to_final_row.end(), gci_flag) + n_final_rows != n + n_total_pivots) {
        std::cerr << "Error in batched_chol: bad count when setting up sig_np_gcis_to_final_row" << std::endl;
        throw std::runtime_error("Error in batched_chol: bad count when setting up sig_np_gcis_to_final_row");
    }
    //if (std::count(sig_np_ibis_to_final_row.begin(), sig_np_ibis_to_final_row.end(), gci_flag) != n_total_pivots) {
    //    std::cerr << "Error in batched_chol: bad count when setting up sig_np_ibis_to_final_row" << std::endl;
    //    throw std::runtime_error("Error in batched_chol: bad count when setting up sig_np_ibis_to_final_row");
    //}

    // Construct a vector that maps from the global compound indices of
    // significant AO pairs to their rows in the final Cholesky factor matrix.
    // For gcis that are not significant, the mapping returns the flag value.
    std::vector<size_t> sig_gcis_to_final_row(n, gci_flag);
    for (size_t gci = 0; gci < n; gci++) { // first do the pivot block rows
        const size_t pivot_row_old = gci_to_pivot_block_row.at(gci); // row before dense Cholesky factorization reordering
        if ( pivot_row_old != gci_flag ) {
            const size_t pivot_row = pivot_block_oldci_to_newci.at(pivot_row_old); // row after reordering
            sig_gcis_to_final_row.at(gci) = pivot_row;
        }
    }
    for (size_t gci = 0; gci < n; gci++) { // then do the non-pivot block rows
        const size_t non_pivot_row = sig_np_gcis_to_final_row.at(gci);
        if ( non_pivot_row != gci_flag ) {
            sig_gcis_to_final_row.at(gci) = non_pivot_row;
        }
    }
    if (std::count(sig_gcis_to_final_row.begin(), sig_gcis_to_final_row.end(), gci_flag) + first_bd.nsig_aop != n) {
        std::cerr << "Error in batched_chol: bad count when setting up sig_gcis_to_final_row" << std::endl;
        throw std::runtime_error("Error in batched_chol: bad count when setting up sig_gcis_to_final_row");
    }

    // Construct a similar vector that maps from significant in-batch indices
    // to their rows in the final Cholesky factor matrix.
    //std::vector<size_t> sig_ibis_to_final_row(first_bd.nsig_aop, gci_flag);
    //for (size_t i = 0; i < first_bd.nsig_aop; i++) {
    //    const size_t gci = first_bd.sig_ao_gcis->at(i);
    //    sig_ibis_to_final_row.at(i) = sig_gcis_to_final_row.at(gci);
    //}
    //if ( std::count(sig_ibis_to_final_row.begin(), sig_ibis_to_final_row.end(), gci_flag) != 0 ) {
    //    std::cerr << "Error in batched_chol: bad count when building sig_ibis_to_final_row" << std::endl;
    //    throw std::runtime_error("Error in batched_chol: bad count when building sig_ibis_to_final_row");
    //}

    // initialize sets that will track which shell quadruplets still need to be calculated
    typedef std::unordered_set<ShellQuadruplets, ShellQuadrupletsHash, ShellQuadrupletsEq> ShellQuadSet;
    std::vector<std::unique_ptr<ShellQuadSet> > sq_for_threads;
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthread = omp_get_num_threads();
        if (tid == 0) {
            sq_for_threads.resize(nthread);
        }
        #pragma omp barrier
        sq_for_threads.at(tid).reset( new ShellQuadSet() );
    }

    outside_pivot_bookkeeping_timer.toggle();
    
    // Batch by batch, load already-calculated ERIs into the out-of pivot block
    // and identify chuncks of ERIs that still need to be calculated.
    for (size_t f = 0; f < bdv.size(); f++) {

        // get a pointer to the batch data object
        BatchData * const bd = &bdv.at(f);

        // Load this batch's saved ERIs from disk.
        eridisk_timer.toggle();
        bd->load_saved_eris_from_disk(f);
        eridisk_timer.toggle();

        // loop over batch's ERI columns
        npiv_blk_fill_timer.toggle();
        #pragma omp parallel for
        for (size_t bcol = 0; bcol < bd->npiv; bcol++) {

            const int tid = omp_get_thread_num();

            // get the global compound index for the ERI column
            const size_t bcol_gci = bd->pivot_gcis->at(bcol);

            // Get the row in the pivot block this ERI column corresponded to
            // before the dense Cholesky factorization reordering.
            const size_t bcol_pbrow_old = gci_to_pivot_block_row.at(bcol_gci);
            if ( bcol_pbrow_old == gci_flag ) {
                #pragma omp critical
                {
                    std::cerr << "Error in batched_chol: bcol_gci was not a pivot" << std::endl;
                    throw std::runtime_error("Error in batched_chol: bcol_gci was not a pivot");
                }
            }

            // get the column in the cholesky factor matrix that this ERI column now corresponds to
            const size_t cfcol = pivot_block_oldci_to_newci.at(bcol_pbrow_old);

            // loop over the batch's ERI rows
            for (size_t brow = 0; brow < bd->nsig_aop; brow++) {

                // get the global compound index for the ERI row
                const size_t brow_gci = bd->eri_row_gcis->at(brow);

                // get the row in the final chol factor matrix this ERI row corresponds to
                const size_t cfrow = sig_np_gcis_to_final_row.at(brow_gci);

                // nothing to do for rows that were chosen as pivots
                if (cfrow == gci_flag) continue;

                // get the ERI value
                const double val = bd->saved_eris->at(brow + bcol * bd->nsig_aop);

                // put the ERI value into the final Cholesky factor matrix
                final_chol_block.at(cfrow + cfcol * n_final_rows) = val;

            }

            // get the shell pair that this ERI column corresponds to
            const size_t col_p = bcol_gci % nao;
            const size_t col_q = bcol_gci / nao;
            const size_t col_s1 = std::max(ao2shell.at(col_p), ao2shell.at(col_q));
            const size_t col_s2 = std::min(ao2shell.at(col_p), ao2shell.at(col_q));

            // loop over significant AO pairs that were not in this batch's ERI storage
            for (size_t a = bd->nsig_aop; a < first_bd.nsig_aop; a++) {

                // get the global compound index for this row
                const size_t gci = first_bd.sig_ao_gcis->at(a);

                // get the shell pair that this row corresponds to
                const size_t row_p = gci % nao;
                const size_t row_q = gci / nao;
                size_t s3 = std::max(ao2shell.at(row_p), ao2shell.at(row_q));
                size_t s4 = std::min(ao2shell.at(row_p), ao2shell.at(row_q));

                // use symmetry to avoid unnecessary ERI evaluations
                size_t s1 = col_s1;
                size_t s2 = col_s2;
                const size_t s12 = s1 + s2 * nshell;
                const size_t s34 = s3 + s4 * nshell;
                if ( s12 < s34 ) {
                    std::swap(s1, s3);
                    std::swap(s2, s4);
                }

                // if we don't have this shell quadruplet yet, add it to the set of needed shell quadruplets
                const ShellQuadruplets sq{s1, s2, s3, s4};
                sq_for_threads.at(tid)->insert(sq);

            }

        }
        npiv_blk_fill_timer.toggle();

        // We no longer need this batch's stored ERIs.
        // Deallocate them and erase them from disk.
        eridisk_timer.toggle();
        bd->saved_eris.reset();
        bd->erase_eris_from_disk(f);
        eridisk_timer.toggle();

    }

    // prepare a vector of the needed shell quadruplets
    outside_pivot_bookkeeping_timer.toggle();
    std::vector<ShellQuadruplets> sqv;
    {
        ShellQuadSet needed_shell_quads;
        for (auto & s : sq_for_threads) {
            needed_shell_quads.insert(s->begin(), s->end());
        }
        sq_for_threads.clear();
        sqv.insert(sqv.end(), needed_shell_quads.begin(), needed_shell_quads.end());
    }
    if (verbose) {
        std::cout << "\nneed to calculate " << sqv.size() << " more shell quadruplets" << std::endl;
    }
    outside_pivot_bookkeeping_timer.toggle();

    // evaluate integrals we still need and put them in the non-pivot block of the final cholesky factor array
    rem_eri_timer.toggle();
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthread = omp_get_num_threads();
        auto tss = sgchol::thread_start_stop(sqv.size(), tid, nthread);
        for (size_t i = tss.first; i < tss.second; i++) {
            const ShellQuadruplets & sq = sqv.at(i);
            const size_t s1 = std::max(sq.s1, sq.s2);
            const size_t s2 = std::min(sq.s1, sq.s2);
            const size_t s3 = std::max(sq.s3, sq.s4);
            const size_t s4 = std::min(sq.s3, sq.s4);
            if ( s1 < s2 || s3 < s4 ) {
                #pragma omp critical
                {
                    std::string m1("Error in batched_chol: found upper triangular shell pair ");
                    std::string m2("when evaluating final integrals");
                    std::cerr << m1 << m2 << std::endl;
                    throw std::runtime_error(m1 + m2);
                }
            }
            engine->fill_block(s1, s2, s3, s4, *work.at(tid));
            //                 p1, p2, p3, p4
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
                    const size_t row34 = sig_np_gcis_to_final_row.at(gci34);
                    const size_t col34 = piv_gcis_to_final_col.at(gci34);
                    if ( row34 == gci_flag && col34 == gci_flag ) continue;
                    for (size_t p2 = 0; p2 < range2; p2++) {
                        const size_t p1start = ( s1 == s2 ? p2 : 0 );
                        for (size_t p1 = p1start; p1 < range1; p1++) {
                            const size_t p1x = start1 + p1;
                            const size_t p2x = start2 + p2;
                            const size_t gci12 = p1x + p2x * nao;
                            const size_t row12 = sig_np_gcis_to_final_row.at(gci12);
                            const size_t col12 = piv_gcis_to_final_col.at(gci12);
                            const bool row_col = ( row12 != gci_flag && col34 != gci_flag );
                            const bool col_row = ( col12 != gci_flag && row34 != gci_flag );
                            double val;
                            if ( row_col || col_row ) {
                                val = work.at(tid)->at(p1 + p2 * stride2 + p3 * stride3 + p4 * stride4);
                            }
                            if ( row_col ) {
                                final_chol_block.at(row12 + col34 * n_final_rows) = val;
                            }
                            if ( col_row ) {
                                final_chol_block.at(row34 + col12 * n_final_rows) = val;
                            }
                        }
                    }
                }
            }
        }
    }
    if ( std::any_of(final_chol_block.begin(), final_chol_block.end(), [=](double x) { return x == val_flag; }) ) {
        std::cerr << "Error in batched_chol: final_chol_block not fully filled" << std::endl;
        throw std::runtime_error("Error in batched_chol: final_chol_block not fully filled");
    }
    rem_eri_timer.toggle();

    // repeat the Cholesky factorization process that was used in the pivot block for the final rows of the Cholesky factor matrix
    bp_chol_timer.toggle();
    {

        // non BLAS version using loops (we keep it here for reference)
        //for (size_t j = 0; j < n_piv_used; j++) {
        //
        //    // scale by diagonal sqrt
        //    for (size_t i = n_total_pivots; i < n_final_rows; i++) {
        //        final_chol_block.at(i + j * n_final_rows) /= largest_in_col.at(j);
        //    }
        //
        //    // Subtract this factor's effect from the rest of the columns.
        //    for (size_t k = j + 1; k < n_piv_used; k++) {
        //        const double kval = final_chol_block.at(k + j * n_final_rows);
        //        for (size_t i = n_total_pivots; i < n_final_rows; i++) {
        //            final_chol_block.at(i + k * n_final_rows) -= final_chol_block.at(i + j * n_final_rows) * kval;
        //        }
        //    }
        //
        //}

        // BLAS version
        const size_t chunk_width_suggestion = 64;
        const size_t n_lower_rows = n_final_rows - n_total_pivots;
        size_t cols_done = 0;
        while ( cols_done < n_piv_used ) {
            const size_t chunk_start = cols_done;
            const size_t chunk_end = std::min(n_piv_used, chunk_start + chunk_width_suggestion);
            const size_t chunk_width = chunk_end - chunk_start;
            for (size_t j = chunk_start; j < chunk_end; j++) {
                const double scale = 1.0 / largest_in_col.at(j);
                double * active_col = final_chol_block.data() + n_total_pivots + j * n_final_rows;
                sgchol::blas::dscal(n_lower_rows, scale, active_col, 1);
                if ( j + 1 == chunk_end )
                    break;
                //for (size_t k = j + 1; k < chunk_end; k++) {
                //    for (size_t i = n_total_pivots; i < n_final_rows; i++) {
                //        final_chol_block.at(i + k * n_final_rows) -=   final_chol_block.at(i + j * n_final_rows)
                //                                                     * final_chol_block.at(k + j * n_final_rows);
                //    }
                //}
                const size_t m = n_lower_rows;
                const size_t n = chunk_end - j - 1;
                const size_t k = 1;
                sgchol::blas::dgemm('N', 'T', m, n, k,
                                    -1.0, active_col, n_final_rows,
                                          active_col - n_total_pivots + j + 1, n_final_rows,
                                     1.0, active_col + n_final_rows, n_final_rows);
            }
            if ( chunk_end != n_piv_used ) {
                //for (size_t k = chunk_start; k < chunk_end; k++) {
                //    for (size_t j = chunk_end; j < n_piv_used; j++) {
                //        for (size_t i = n_total_pivots; i < n_final_rows; i++) {
                //            final_chol_block.at(i + j * n_final_rows) -=   final_chol_block.at(i + k * n_final_rows)
                //                                                         * final_chol_block.at(j + k * n_final_rows);
                //        }
                //    }
                //}
                const size_t m = n_lower_rows;
                const size_t n = n_piv_used - chunk_end;
                const size_t k = chunk_width;
                double * chunk_start_ptr = final_chol_block.data() + n_total_pivots + chunk_start * n_final_rows;
                sgchol::blas::dgemm('N', 'T', m, n, k,
                                    -1.0, chunk_start_ptr, n_final_rows,
                                          chunk_start_ptr - n_total_pivots + chunk_end, n_final_rows,
                                     1.0, chunk_start_ptr + chunk_width * n_final_rows, n_final_rows);
            }
            cols_done = chunk_end;
        }

    }
    bp_chol_timer.toggle();
    
    // the end of the block, corresponding to unused pivots, is not needed
    outside_pivot_bookkeeping_timer.toggle();
    final_chol_block.resize(n_piv_used * n_final_rows);

    // put the Cholesky factors into the output
    sgchol::BatchedResult result;
    result.nfactor = n_piv_used;
    result.nsig_aop = n_final_rows;
    result.L = storage_for_L;
    result.pvals.reset( new std::vector<size_t>(n_final_rows, gci_flag) );
    result.qvals.reset( new std::vector<size_t>(n_final_rows, gci_flag) );
    for (size_t gci = 0; gci < n; gci++) {
        const size_t row = sig_gcis_to_final_row.at(gci);
        if ( row != gci_flag ) {
            result.pvals->at(row) = gci % nao;
            result.qvals->at(row) = gci / nao;
        }
    }
    if ( std::any_of(result.pvals->begin(), result.pvals->end(), [=](size_t x) { return x == gci_flag; }) ) {
        std::cerr << "Error in batched_chol: result.pvals not fully filled" << std::endl;
        throw std::runtime_error("Error in batched_chol: result.pvals not fully filled");
    }
    result.pivot_gcis.reset( new std::vector<size_t>() );
    for (auto bd = bdv.begin(); bd != bdv.end(); bd++) {
        result.pivot_gcis->insert(result.pivot_gcis->end(), bd->pivot_gcis->begin(), bd->pivot_gcis->end());
    }
    if ( result.pivot_gcis->size() != n_total_pivots ) {
        std::cerr << "Error in batched_chol: result.pivot_gcis has wrong size" << std::endl;
        throw std::runtime_error("Error in batched_chol: result.pivot_gcis has wrong size");
    }
    outside_pivot_bookkeeping_timer.toggle();

    // perform engine finalization for each thread
    misc_timer.toggle();
    engine->finalize_for_all_threads();
    misc_timer.toggle();

    //// reinitialize the scratch directory (this deletes all the scratch files we used)
    //scratch_prep_timer.toggle();
    //sgchol::prepare_scratch_dir();
    //scratch_prep_timer.toggle();

    misc_timer.toggle();
    if (verbose) {
        std::cout << std::endl;
    }

    // return the factorization
    misc_timer.toggle();
    return result;

}
