#ifndef SGCHOLESKY_BC_DETAIL_BATCH_DATA_HPP
#define SGCHOLESKY_BC_DETAIL_BATCH_DATA_HPP

#include <memory>
#include <vector>
#include <cstdlib>
#include "../shell_pair_info.hpp"

namespace sgchol {

/**
 * @class BatchData
 * @brief Holds data for a batch of cholesky pivots.
 *
 *  This class holds data related to one batch of cholesky pivots.
 *
 *  Each pivot is a pair of AO indices.
 *
 *  There are two indexations used for these pivots:
 *
 *    1. The global compound index (gci).  If the AO indices are p and q,
 *       the gci is given by p + q * nao,
 *       where nao is the number of atomic orbitals.
 *
 *    2. The in-batch index (ibi).  During batch construction,
 *       still-significant AO index pairs are sorted into new orderings.
 *       An AO pair's ibi is its position in the current ordering:
 *       0, 1, 2, 3, ..., nsig_aop - 1.
 *
 */
class BatchData {

public:

    /**
     * @brief The number of pivots found in this batch.
     */
    size_t npiv;

    /**
     * @brief The number of significant shell pairs in this batch.
     * 
     * Significance is determined by whether the diagonal value is greater than the tolerance
     * when the batch is first being set up.
     */
    size_t nsig_shp;

    /**
     * @brief The number of significant AO pairs in this batch.
     * 
     * Significance is determined by whether the diagonal value is greater than the tolerance
     * when the batch is first being set up.
     */
    size_t nsig_aop;

    /**
     * @brief The number of active shell pairs in this batch.
     * 
     * Active pairs are those that may contribute pivots in this batch.
     */
    size_t nact_shp;

    /**
     * @brief The number of active AO pairs in this batch.
     * 
     * Active pairs are those that may contribute pivots in this batch.
     */
    size_t nact_aop;

    /**
     * @brief The Cholesky factors built in this batch.
     */
    std::shared_ptr<std::vector<double> > cfs;

    /**
     * @brief The global compound indices for significant AO pairs in this batch.
     *
     *    Each batch has its own re-sorted ordering of the
     *    still-significant AO pairs.  In this batch,
     *    sig_ao_gcis->at(i) is the global compound index
     *    of the AO pair with in-batch index i
     *    (i.e., the AO pair in position i in the current ordering).
     *
     */
    std::shared_ptr<std::vector<size_t> > sig_ao_gcis;

    /**
     * @brief The global compound indices for the pivots selected in this batch.
     */
    std::shared_ptr<std::vector<size_t> > pivot_gcis;

    /**
     * @brief The in-batch indices for the pivots selected in this batch.
     */
    std::shared_ptr<std::vector<size_t> > pivot_ibis;

    /**
     * @brief Will map the pivot index to the pivot block column index.
     *
     *    The ith pivot in this batch corresponds to column 
     *    pivot_ind_to_pivot_block_col->at(i) of the
     *    full pivot x pivot block of the ERI matrix.
     *
     */
    std::shared_ptr<std::vector<size_t> > pivot_ind_to_pivot_block_col;

    /**
     * @brief The saved electron repulsion integrals from this batch.
     *
     *    For each selected pivot (p,q), we will save the nsig_aop
     *    original ERI values (pq|**) that were calculated.
     *    These ERIs are saved in column major format, so that
     *    save_eris->at(i + j * nsig_aop) is the ERI value
     *    for the ith significant AO pair and the jth pivot.
     *
     */
    std::shared_ptr<std::vector<double> > saved_eris;

    /**
     * @brief The global compound indices of the rows of the saved ERIs.
     *
     *    Row i of saved_eris corresponds to the AO pair with
     *    global compound index eri_row_gcis->at(i).
     *
     */
    std::shared_ptr<std::vector<size_t> > eri_row_gcis;

    BatchData();
    void allocate_space();
    void get_active_pairs(const size_t n_suggested_ao_pairs, const std::vector<ShellPairInfo> & spivec);
    void check_active_vs_significant() const;
    void prep_sig_pairs(const double t, const size_t nao, const std::vector<ShellPairInfo> & spivec);
    void record_next_pivot(const size_t gci, const size_t ibi);
    void trim(const size_t nao, const std::vector<size_t> & ao2shell);
    void reorder(const size_t nr, const std::vector<size_t> & order_guide, std::vector<double> & wv, std::vector<size_t> & wvst);
    void send_saved_eris_to_disk(const size_t batch_num);
    void load_saved_eris_from_disk(const size_t batch_num);
    void erase_eris_from_disk(const size_t batch_num);
    std::string eri_fname(const size_t batch_num) const;

};

void verify_total_pivot_number(const size_t n_total_pivots, const std::vector<BatchData> & bdv);

} // end namespace sgchol

#endif