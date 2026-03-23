#include <iostream>
#include <iomanip>
#include <exception>
#include <stdexcept>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <string>
#include <utility>
#include <omp.h>
#include "batch_data.hpp"
#include "../fileio/scratch_handling.hpp"

/**
 * @brief Default constructor for BatchData.
 */
sgchol::BatchData::BatchData() {
    npiv = 0;
    nsig_shp = 0;
    nsig_aop = 0;
    nact_shp = 0;
    nact_aop = 0;
    pivot_gcis.reset( new std::vector<size_t>() );
    pivot_ibis.reset( new std::vector<size_t>() );
}

/**
 * @brief Allocates space to hold the Cholesky factors, saved ERIs, and ERI row gcis for this batch.
 */
void sgchol::BatchData::allocate_space() {
    cfs.reset( new std::vector<double>(nsig_aop * nact_aop, 0.0) );
    saved_eris.reset( new std::vector<double>(nsig_aop * nact_aop, 0.0) );
}

/**
 * @brief Determines the number of active shell pairs and AO pairs in this batch.
 * @param n_suggested_ao_pairs The suggested minimum number of AO pairs to use in this batch.
 * @param spivec The vector of ShellPairInfo objects this batch is using.
 */
void sgchol::BatchData::get_active_pairs(const size_t n_suggested_ao_pairs, const std::vector<ShellPairInfo> & spivec) {
    nact_shp = 0;
    nact_aop = 0;
    for (size_t i = 0; i < nsig_shp && nact_aop < n_suggested_ao_pairs; i++) {
        nact_shp += 1;
        nact_aop += spivec.at(i).naop();
    }
    if (nact_shp == 0) {
        std::cerr << "Error in batched_chol: found no active shell pairs" << std::endl;
        throw std::runtime_error("Error in batched_chol: found no active shell pairs");
    }
    if (nact_aop == 0) {
        std::cerr << "Error in batched_chol: found no active ao pairs" << std::endl;
        throw std::runtime_error("Error in batched_chol: found no active ao pairs");
    }
}

/**
 * @brief Ensure that there are at least as many significant pairs as active pairs.
 */
void sgchol::BatchData::check_active_vs_significant() const {
    if ( nsig_shp < nact_shp ) {
        std::cerr << "Error in BatchData: nsig_shp < nact_shp" << std::endl;
        throw std::runtime_error("Error in BatchData: nsig_shp < nact_shp");
    }
    if ( nsig_aop < nact_aop ) {
        std::cerr << "Error in BatchData: nsig_aop < nact_aop" << std::endl;
        throw std::runtime_error("Error in BatchData: nsig_aop < nact_aop");
    }
}

/**
 * @brief Set up data related to the significant AO pairs for this batch.
 *
 * @param t The threshold for significance in this batch.
 * @param nao The number of atomic orbitals.
 * @param spivec The shell pair info vector that holds the shell pairs
 *               in the order that will be used for this batch.
 */
void sgchol::BatchData::prep_sig_pairs(const double t, const size_t nao, const std::vector<ShellPairInfo> & spivec) {

    // first, set the number of significant shell pairs
    nsig_shp = std::accumulate(spivec.begin(), spivec.end(), size_t(0),
                                [=](size_t sum, const ShellPairInfo & spi)
                                    { return sum + size_t(spi.max_diag_val >= t ? 1 : 0); });
    if ( nsig_shp == 0 ) {
        std::cerr << "In prep_sig_pairs, nsig_shp must be nonzero" << std::endl;
        throw std::runtime_error("In prep_sig_pairs, nsig_shp must be nonzero");
    }
    
    // next, set the number of significant AO pairs
    nsig_aop = 0;
    for (size_t i = 0; i < nsig_shp; i++) {
        nsig_aop += spivec.at(i).naop();
    }
    
    // finally, set up the global compound indices for the significant AO pairs
    sig_ao_gcis.reset( new std::vector<size_t>(nsig_aop, 0) );
    size_t x = 0;
    std::vector<size_t> pvals, qvals;
    for (size_t i = 0; i < nsig_shp; i++) {
        spivec.at(i).get_p_and_q_vals(pvals, qvals);
        for (size_t j = 0; j < spivec.at(i).naop(); j++, x++) {
            sig_ao_gcis->at(x) = pvals.at(j) + qvals.at(j) * nao;
        }
    }
    if ( x != nsig_aop ) {
        std::cerr << "Error in BatchData::prep_sig_pairs: x != nsig_aop" << std::endl;
        throw std::runtime_error("Error in BatchData::prep_sig_pairs: x != nsig_aop");
    }

    // since we will not be reordering the saved ERI rows, we can save the ERI row gcis now
    eri_row_gcis.reset( new std::vector<size_t>(*sig_ao_gcis) );

}

/**
 * @brief Record the next pivot index and increment the number of Cholesky factors.
 *
 * @param gci The global compound index of the AO pair selected as the next pivot.
 *            If the AO indices for the pivot are p and q, then the global compound
 *            index is p + q * nao, where nao is the number of atomic orbitals.
 * @param ibi The in-batch index of the AO pair selected as the next pivot.
 */
void sgchol::BatchData::record_next_pivot(const size_t gci, const size_t ibi) {
    
    // record the global compount index of the AO pair selected as the next pivot
    pivot_gcis->push_back(gci);

    // record the in-batch index of the AO pair selected as the next pivot
    pivot_ibis->push_back(ibi);

    // increment the number of Cholesky factors for this batch
    npiv++;

}

/**
 * @brief Trim the batch's storage down to the minimum necessary size and ensure contiguous shell pairs.
 */
void sgchol::BatchData::trim(const size_t nao, const std::vector<size_t> & ao2shell) {

    // check that we have the right number of pivots and pivot gcis
    if (pivot_gcis->size() != npiv) {
        std::cerr << "Error in BatchData::trim: pivot_gcis->size() != npiv" << std::endl;
        throw std::runtime_error("Error in BatchData::trim: pivot_gcis->size() != npiv");
    }
    if (pivot_ibis->size() != npiv) {
        std::cerr << "Error in BatchData::trim: pivot_ibis->size() != npiv" << std::endl;
        throw std::runtime_error("Error in BatchData::trim: pivot_ibis->size() != npiv");
    }

    //std::cout << "\ninitial ordering of pivots on entry to BatchData::trim:" << std::endl;
    //for (size_t i = 0; i < npiv; i++) {
    //    std::cout <<      " gci = " << std::setw(4) << pivot_gcis->at(i)
    //              << "  and ibi = " << std::setw(4) << pivot_ibis->at(i) << std::endl;
    //}

    // struct that will help us sort the new pivots and corresponding data columns
    struct PivSortHelper {
        size_t gci;
        const double * cf_ptr; 
        const double * eri_ptr; 
        std::pair<size_t,size_t> shell_pair;
        bool operator<(const PivSortHelper & other) const {
            return shell_pair < other.shell_pair;
        }
    };
    
    // Get a new ordering of the pivots and corresponding data columns
    // that groups pivots from the same shell pair together.
    std::vector<PivSortHelper> piv_sort_vec(npiv);
    for (size_t i = 0; i < npiv; i++) {
        const size_t p = pivot_gcis->at(i) % nao;
        const size_t q = pivot_gcis->at(i) / nao;
        piv_sort_vec.at(i) = PivSortHelper{pivot_gcis->at(i),
                                                  cfs->data() + pivot_ibis->at(i) * nsig_aop,
                                           saved_eris->data() + pivot_ibis->at(i) * nsig_aop,
                                           std::make_pair(ao2shell.at(p), ao2shell.at(q))};
    }
    std::sort(piv_sort_vec.begin(), piv_sort_vec.end());

    // Reorder the pivots and corresponding data columns
    auto trimmed_cfs = std::make_shared<std::vector<double> >(nsig_aop * npiv, 0.0);
    auto trimmed_eri = std::make_shared<std::vector<double> >(nsig_aop * npiv, 0.0);
    for (size_t i = 0; i < npiv; i++) {
        PivSortHelper & psh = piv_sort_vec.at(i);
        pivot_gcis->at(i) = psh.gci;
        pivot_ibis->at(i) = i;
        std::copy(psh.cf_ptr,  psh.cf_ptr  + nsig_aop, trimmed_cfs->data() + i * nsig_aop);
        std::copy(psh.eri_ptr, psh.eri_ptr + nsig_aop, trimmed_eri->data() + i * nsig_aop);
    }

    // replace the Cholesky factors and the stored ERIs with the trimmed versions
    cfs = trimmed_cfs;
    saved_eris = trimmed_eri;

    //std::cout << "\nfinal ordering of pivots on entry to BatchData::trim:" << std::endl;
    //for (size_t i = 0; i < npiv; i++) {
    //    std::cout <<      " gci = " << std::setw(4) << pivot_gcis->at(i)
    //              << "  and ibi = " << std::setw(4) << pivot_ibis->at(i) << std::endl;
    //}

//    // function used to trim the Cholesky factors and the stored ERIs
//    auto trim_fcn = [&](std::shared_ptr<std::vector<double> > & data_vec_sp) {
//        auto trimmed = std::make_shared<std::vector<double> >(nsig_aop * npiv, 0.0);
//        auto cp_target = trimmed->begin();
//        for (auto bp = pivot_ibis->begin(); bp != pivot_ibis->end(); bp++) {
//            if ( *bp >= nact_aop ) {
//                std::cerr << "Error in BatchData::trim: *bp >= nact_aop" << std::endl;
//                throw std::runtime_error("Error in BatchData::trim: *bp >= nact_aop");
//            }
//            auto cp_start = data_vec_sp->begin() + (*bp) * nsig_aop;
//            std::copy(cp_start, cp_start + nsig_aop, cp_target);
//            cp_target = cp_target + nsig_aop;
//        }
//        data_vec_sp = trimmed;
//    };
//
//    // trim the Cholesky factors and the stored ERIs
//    trim_fcn(cfs);
//    trim_fcn(saved_eris);

}

/**
 * @brief Reorder the batch's storage to match a new ordering of the first so many AO pairs.
 *
 * @param nr The number of AO pairs being reordered.
 * @param order_guide Defines the new ordering.
 * @param wv A workspace vector used for resorting doubles.
 * @param wvst A workspace vector used for resorting size_t.
 */
void sgchol::BatchData::reorder(const size_t nr, const std::vector<size_t> & order_guide, std::vector<double> & wv, std::vector<size_t> & wvst) {

    // prepare the thread's workspace for the reordering
    if (  wv.size() < nr)   wv.resize(nr, 0.0);
    if (wvst.size() < nr) wvst.resize(nr, 0  );

    // reorder the significant AO pair gcis
    //std::vector<size_t> updated_gcis(nr, 0);
    //std::fill(wvst.begin(), wvst.begin() + nr, 0);
    size_t * sig_ao_gcis_data = sig_ao_gcis->data();
    for (size_t y = 0; y < nr; y++) {
        //wvst.at(order_guide.at(y)) = sig_ao_gcis->at(y);
        wvst[order_guide[y]] = sig_ao_gcis_data[y];
    }
    std::copy(wvst.begin(), wvst.begin() + nr, sig_ao_gcis->begin());

    // reorder the elements of the Cholesky factors
    double * fctr_ptr = cfs->data();
    for (size_t k = 0; k < npiv; k++) {

        // reorder the Cholesky factor
        for (size_t y = 0; y < nr; y++) {
            //wv.at(order_guide.at(y)) = fctr_ptr[y];
            wv[order_guide[y]] = fctr_ptr[y];
        }
        std::copy(wv.begin(), wv.begin() + nr, fctr_ptr);

        // move pointer to next Cholesky factor
        fctr_ptr = fctr_ptr + nsig_aop;

    }

}

/**
 * @brief Checks that the total number of pivots is equal to the sum of the pivot counts for each batch.
 *
 * @param n_total_pivots The total number of pivots.
 * @param bdv The vector of objects that hold the data for each batch.
 */
void sgchol::verify_total_pivot_number(const size_t n_total_pivots, const std::vector<BatchData> & bdv) {
    size_t ntot = 0;
    for (auto bd = bdv.begin(); bd != bdv.end(); bd++) {
        ntot += bd->npiv;
    }
    if (ntot != n_total_pivots) {
        std::cerr << "Error in verify_total_pivot_number: ntot = " << ntot << " but n_total_pivots = " << n_total_pivots << std::endl;
        throw std::runtime_error("Error in verify_total_pivot_number: ntot != n_total_pivots");
    }
}

/**
 * @brief Returns the filename to use for the batch's saved ERIs.
 * 
 * @param batch_num The batch number.
 * @return The filename.
 */
std::string sgchol::BatchData::eri_fname(const size_t batch_num) const {
    return "saved_eris_batch_" + std::to_string(batch_num) + ".sgchol_data";
}

/**
 * @brief Saves the batch's saved ERIs to disk and deallocates them.
 *
 * @param batch_num The batch number.
 */
void sgchol::BatchData::send_saved_eris_to_disk(const size_t batch_num) {
    sgchol::write_to_scratch(eri_fname(batch_num), *saved_eris);
    saved_eris.reset();
}

/**
 * @brief Loads the batch's saved ERIs from disk.
 *
 * @param batch_num The batch number.
 */
void sgchol::BatchData::load_saved_eris_from_disk(const size_t batch_num) {
    saved_eris.reset( new std::vector<double>() );
    sgchol::read_from_scratch(eri_fname(batch_num), *saved_eris);
}

/**
 * @brief Deletes the batch's saved ERIs from disk.
 *
 * @param batch_num The batch number.
 */
void sgchol::BatchData::erase_eris_from_disk(const size_t batch_num) {
    std::vector<double> empty;
    sgchol::write_to_scratch(eri_fname(batch_num), empty);
}