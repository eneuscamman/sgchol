#ifndef SGCHOLESKY_BATCHED_CHOLESKY_HPP
#define SGCHOLESKY_BATCHED_CHOLESKY_HPP

#include <cstddef>
#include <memory>
#include <vector>
#include <string>
#include "int_engine_base.hpp"

namespace sgchol {

    /**
     * @class BatchedResult
     * @brief Stores the results of a batched Cholesky factorization.
     */
    class BatchedResult {

        public:

        /**
         * @brief the number of atomic orbitals
         */
        size_t nao;

        /**
         * @brief the number of cholesky factors
         */
        size_t nfactor;

        /**
         * @brief the number of significant AO pairs
         */
        size_t nsig_aop;

        /**
         * @brief the tolerance used in the factorization
         */
        double tol;

        /**
         * @brief The global compound indices of the pivots used to build the Cholesky factors, in no particular order.
         *
         *  Note that it is possible for pivot_gcis->size() to be larger than nfactor,
         *  as the final factorization can be more efficient than the initial batched process
         *  that identifies the pivots to use.
         */
        std::shared_ptr<std::vector<size_t> > pivot_gcis;

        /**
         * @brief pvals->at(i) holds the AO index p (where p >= q) corresponding to the i-th row of L.
         */
        std::shared_ptr<std::vector<size_t> > pvals;

        /**
         * @brief qvals->at(i) holds the AO index q (where p >= q) corresponding to the i-th row of L.
         */
        std::shared_ptr<std::vector<size_t> > qvals;

        /**
         * @brief The nsig_aop x nfactor Cholesky factor matrix in column-major order.
         */
        std::shared_ptr<std::vector<double> > L;

        /**
         * @brief Uses the Cholesky factorization to build the dense 4-index ERIs.
         *
         * @param eris On exit, the nao x nao x nao x nao dense ERI array.
         */
        void build_dense_4index_eris(std::vector<double> & eris) const;

    };

    BatchedResult batched_chol(const std::string & basis,
                               const std::string & xyz,
                               const double tol,
                               const std::string & ie_backend = "default",
                               const std::string & xyz_style = "pyscf",
                               const bool verbose = false);

    BatchedResult batched_chol(sgchol::IntEngineBase * engine, const double tol, const bool verbose = false, const bool use_disk = true);

    BatchedResult batched_chol_new(sgchol::IntEngineBase * engine, const double tol, const bool verbose = false, const bool use_disk = true);

} // end namespace sgchol

#endif