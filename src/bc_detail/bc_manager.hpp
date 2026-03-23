#ifndef SGCHOLESKY_BC_DETAIL_BC_MANAGER_HPP
#define SGCHOLESKY_BC_DETAIL_BC_MANAGER_HPP

#include <cstddef>
#include <memory>
#include <vector>
#include <map>
#include "../shell_pair_info.hpp"
#include "../int_engine_base.hpp"
#include "../batched_cholesky.hpp"
#include "batch_data.hpp"

namespace sgchol {

/**
 * @class BatchedCholManager
 * @brief Class that organizes the data and methods for the batched Cholesky algorithm.
 *
 * Some acronyms used in the code:
 *
 *        AO - atomic orbital
 *       gci - global compound index (for AO indices p and q, the gci = p + nao * q)
 *      bdmc - before dense matrix cholesky
 *      admc - after dense matrix cholesky
 *
 */
class BatchedCholManager {

    public:

    BatchedCholManager(IntEngineBase * ie, const double tol_in, const bool verb_in, const bool use_disk_in);
    void run(IntEngineBase * ie, BatchedResult & result);

    private:

    /**
     * @brief the decomposition tolerance
     */
    double tol;

    /**
     * @brief number of atomic orbitals
     */
    size_t nao;

    /**
     * @brief number of shells
     */
    size_t nshell;

    /**
     * @brief dimension of the two-electron integral matrix
     */
    size_t n;

    /**
     * @brief whether to produce verbose output
     */
    bool verbose;

    /**
     * @brief whether to use disk storage for saved ERIs
     */
    bool use_disk;

    /**
     * @brief starting AO index for each shell
     */
    std::vector<size_t> shell_strts;

    /**
     * @brief ending AO index for each shell
     */
    std::vector<size_t> shell_stops;

    /**
     * @brief a vector that maps AO indices to their shells
     */
    std::vector<size_t> ao2shell;

    /**
     * @brief double work vectors for each thread
     */
    std::vector<std::shared_ptr<std::vector<double> > > work;

    /**
     * @brief size_t work vectors for each thread
     */
    std::vector<std::shared_ptr<std::vector<size_t> > > workst;

    /**
     * @brief vector storing information about the shell pairs
     */
    std::vector<ShellPairInfo> shell_pair_vec; // was shell_pair_diags

    /**
     * @brief the total number of pivots found across all batches
     */
    size_t n_total_pivots;

    /**
     * @brief a vector that will hold data for each batch
     */
    std::vector<sgchol::BatchData> bdv;

    /**
     * @brief the biggest of the original ERI diagonals
     */
    double biggest_original_diag;

    /**
     * @brief vector that will first hold the pivot block, then the L matrix of cholesky factors
     */
    std::shared_ptr<std::vector<double> > storage_for_L;

    /**
     * @brief the gcis for all pivots in the ordering used before the dense matrix cholesky is performed
     */
    std::vector<size_t> pivot_gcis_bdmc; // was: gcis_in_order

    /**
     * @brief the gcis for all pivots in the ordering used after the dense matrix cholesky is performed
     */
    std::vector<size_t> pivot_gcis_admc;

    /**
     * @brief flag value to indicate that an index has not yet been set
     */
    size_t ind_flag; // was gci_flag

    /**
     * @brief flag value to indicate that a value has not yet been set
     */
    double val_flag;

    /**
     * @brief maps from gci values to the pivot block row index in the ordering before the dense matrix cholesky
     *
     * The mapping returns the flag index for gcis that are not pivots.
     */
    std::vector<size_t> gci_to_pbrow_bdmc; // was gci_to_pivot_block_row

    /**
     * @brief maps from gci values to the pivot block row index in the ordering after the dense matrix cholesky
     *
     * The mapping returns the flag index for gcis that are not pivots.
     */
    std::vector<size_t> gci_to_pbrow_admc; // was piv_gcis_to_final_col

    /**
     * @brief maps from significant, non-pivot gci values to their rows in the final Cholesky factor matrix.
     *
     * The mapping returns the flag index for gcis that are not significant and for gcis that are pivots.
     */
    std::vector<size_t> sig_np_gcis_to_final_row;

    /**
     * @brief maps from significant gci values to their rows in the final Cholesky factor matrix.
     *
     * The mapping returns the flag index for gcis that are not significant.
     */
    std::vector<size_t> sig_gcis_to_final_row;

    /**
     * @brief maps post-dense-mat-cholesky pivot block column indices to their pre-dense-mat-cholesky positions
     */
    std::vector<size_t> pbci_new_to_old; // was pivot_block_newci_to_oldci

    /**
     * @brief maps pre-dense-mat-cholesky pivot block column indices to their post-dense-mat-cholesky positions
     */
    std::vector<size_t> pbci_old_to_new; // was pivot_block_oldci_to_newci

    /**
     * @brief using the post-dense-mat-cholesky ordering, holds the largest value in each column of the pivot block
     *
     * This is the value used to scale the rest of that column during the cholesky factorization algorithm.
     *
     */
    std::vector<double> largest_in_col;

    /**
     * @brief the number of pivots that were actually used in the dense matrix cholesky factorization
     */
    size_t n_piv_used;

    /**
     * @brief the number of rows in the final L matrix of cholesky factors
     */
    size_t n_final_rows;

    /**
     * @brief When not storing saved ERIs on disk, this map holds them in memory.
     */
    std::map<size_t, std::shared_ptr<std::vector<double> > > eri_memory_storage;

    void initialize_shell_pairs(IntEngineBase * ie);
    bool prepare_for_next_batch(const size_t batch_size, BatchData & currbd);
    void compute_batch_integrals(IntEngineBase * ie, BatchData & currbd);
    void subtract_previous_batch_cfs(BatchData & currbd);
    void get_next_pivot(BatchData & currbd, size_t & ibi, size_t & sh_pair, double & val, size_t & gci);
    void get_batch_pivots(BatchData & currbd);
    void fill_pivot_block();
    void dense_matrix_cholesky();
    void create_post_dmc_mappings();
    void saved_ERIs_into_below_pivot();
    void calculate_remaining_ERIs_below_pivot(IntEngineBase * ie);
    void finalize_cholesky_factors();
    void prepare_result(BatchedResult & result);
    void save_eris_to_memory(const size_t batch_num, BatchData & bd);
    void load_eris_from_memory(const size_t batch_num, BatchData & bd);

};

} // end namespace sgchol

#endif