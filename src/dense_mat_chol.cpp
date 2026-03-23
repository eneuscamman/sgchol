#include <iostream>
#include <iomanip>
#include <exception>
#include <stdexcept>
#include <utility>
#include <algorithm>
#include <cmath>
#include "dense_mat_chol.hpp"
#include "utilities.hpp"
#include "blas_interface.hpp"
#include "timers.hpp"

/**
 * @brief Performs an in-place Cholesky decomposition of a dense matrix.
 *
 *   The input matrix (let's call it M) is overwritten with the Cholesky factors
 *   (let's call them L).  Both matrices are in column-major order.
 *   If reorder_rows is false (which is the default), then
 *   the original matrix can be rebuilt within tol via
 *
 *             M = L @ L^T
 * 
 *   where @ and ^T mean matrix multiplication and transpose, respectively.
 *
 *   The Cholesky factors are arranged in descending order of magnitude.
 *   This means that the largest magnitude element of column i in L is
 *   >= the largest magnitude element of column i+1.
 *
 *   The k-th column of L (i.e. the k-th Chowlesky factor) corresponds to
 *   column oci.at(k) of the original matrix M.
 *   If reorder_rows is true, then the rows of L are also reordered this way.
 *   In that case, the expression above produces a version of M whose
 *   rows and columns are permuted.
 *
 * @param n The dimension of the input matrix.
 * @param A On entry, the square, symmetric, positive semi-definite matrix M.
 *          On exit, the Cholesky factors L.  Note that the resulting matrix
 *          is not guaranteed to be lower-triangular.
 *          The columns are reordered to achieve descending magnitude.
 *          If reorder_rows is false, then the rows of L correspond to
 *          those of the original matrix M.
 *          Otherwise, they are reordered to correspond to the reordered columns.
 * @param oci On exit, holds the original column indices of the Cholesky factors.
 * @param lic On exit, holds the largest-in-column values for the columns of L.
 * @param tol The tolerance for the decomposition.  Rebuilding the original matrix
 *            using the Cholesky factors will result in a matrix in which every element
 *            is within tol of the original value.
 * @param reorder_rows If true, the rows of the Cholesky factors are also reordered.
 *                     Default is false.
 * @return The number of non-zero columns in L, which is the number of Cholesky factors.
 */
size_t sgchol::dense_matrix_cholesky(const size_t n, std::vector<double> & A, std::vector<size_t> & oci,
                                     std::vector<double> & lic, const double tol, const bool reorder_rows) {

    // check that the input matrix is the expected size
    if (A.size() != n * n) {
        std::cerr << "dense_matrix_cholesky: the input matrix A should be n by n." << std::endl;
        throw std::invalid_argument("dense_matrix_cholesky: the input matrix A should be n by n.");
    }

    // initialize the original-column-index and largest-in-column vectors
    const size_t oci_flag = n + 10;
    oci.assign(n, oci_flag); // use a flag to indicate that the column has not been used yet
    lic.assign(n, 0.0);

    // nothing to do if the matrix is empty
    if (n == 0) {
        return 0;
    }

    // Set the minimum dimensions for using threading in various operations.
    const size_t min_dim_for_n_len_argmax = 128 * 128;
    const size_t min_dim_for_n_len_swap   = 128 * 128 * 16; // larger because swappig is memory-bound
    const size_t min_multadds_for_gemm    = 128 * 128 * 8;

    //// Set the minimum number of cols/rows for one thread to handle.
    //// This helps avoid cache thrashing and unnecessary threading overhead.
    //const size_t min_cols_per_thread = 256;

    //// determine the number of threads available
    //int threads_available;
    //#pragma omp parallel
    //{
    //    const int tid = sgchol::get_thread_num();
    //    if (tid == 0) threads_available = sgchol::get_num_threads();
    //}

    //// get the number of threads to use when splitting rows/cols among threads
    //const int nthreads_for_cols = sgchol::max_threads_with_min_work(threads_available, n, min_cols_per_thread);
    //std::cout << "dense_matrix_cholesky: using " << nthreads_for_cols << " threads for column/row operations." << std::endl;

    // prepare the initial ordering and diagonal
    std::vector<size_t> new_ordering(n);
    std::vector<double> diag(n, 0.0);
    for (size_t i = 0; i < n; i++) {
        diag.at(i) = A.at(i * n + i);
        new_ordering.at(i) = i;
    }

    // initialize a count of the cholesky factors
    size_t cfc = 0;

    // function that returns the index of the column (in the current ordering) that will be the next pivot
    auto get_next_pivot = [&] () {
        const bool use_at = true;
        //const size_t p = sgchol::threaded_argmax(diag, use_at);
        //size_t p = 0;
        //double global_max = diag.at(0);
        //# pragma omp parallel num_threads(nthreads_for_cols)
        //{
        //    size_t local_pos = 0;
        //    double local_max = diag[0];
        //    # pragma omp for schedule(static)
        //    for (size_t i = 0; i < n; i++) {
        //        if (diag[i] > local_max) {
        //            local_max = diag[i];
        //            local_pos = i;
        //        }
        //    }
        //    # pragma omp critical
        //    {
        //        if (global_max < local_max) {
        //            p = local_pos;
        //            global_max = local_max;
        //        }
        //    }
        //}
        size_t p;
        if ( n >= min_dim_for_n_len_argmax )
            p = sgchol::blas::idamax(n, diag.data(), 1);
        else
            p = sgchol::blas::ser::idamax(n, diag.data(), 1);
        if ( p < cfc ) {
            std::cerr << "dense_matrix_cholesky: next pivot index should not be an existing pivot" << std::endl;
            std::cerr << "diag.at(p) = " << std::setw(30) << std::setprecision(12) << std::scientific << diag.at(p) << std::endl;
            std::cerr << "diag values:" << std::endl;
            for (size_t i = 0; i < diag.size(); i++)
              std::cerr << "             " << std::setw(30) << std::setprecision(12) << std::scientific << diag.at(i) << std::endl;
            throw std::runtime_error("dense_matrix_cholesky: next pivot index should not be an existing pivot");
        }
        return p;
    };

    // function that swaps columns and rows so that the provided column can be the next pivot
    auto swap_to_next = [&] (const size_t p) {
        const size_t q = cfc - 1; // column to swap with
        if ( p < q ) {
            std::cerr << "dense_matrix_cholesky: swap_columns encountered too-low next pivot" << std::endl;
            throw std::runtime_error("dense_matrix_cholesky: swap_columns encountered too-low next pivot");
        }
        if (p == q) { // nothing to do, it's already that column
            return q;
        }
        std::swap(new_ordering.at(p), new_ordering.at(q));
        std::swap(diag.at(p), diag.at(q));

        // swap columns p and q
        if ( n >= min_dim_for_n_len_swap )
                 sgchol::blas::dswap(n, A.data() + p * n, 1, A.data() + q * n, 1);
        else
            sgchol::blas::ser::dswap(n, A.data() + p * n, 1, A.data() + q * n, 1);
        //#pragma omp parallel for num_threads(nthreads_for_cols) schedule(static) if(nthreads_for_cols > 1)
        //for (size_t i = 0; i < n; i++) { // swap columns p and q
        //    std::swap(A[i + p * n], A[i + q * n]);
        //}

        // swap rows p and q
        if ( n >= min_dim_for_n_len_swap )
                 sgchol::blas::dswap(n, A.data() + p, n, A.data() + q, n);
        else
            sgchol::blas::ser::dswap(n, A.data() + p, n, A.data() + q, n);
        //#pragma omp parallel for num_threads(nthreads_for_cols) schedule(static) if(nthreads_for_cols > 1)
        //for (size_t i = 0; i < n; i++) { // swap rows p and q
        //    std::swap(A[p + i * n], A[q + i * n]);
        //}

        return q;
    };

    // get the initial pivot to use
    size_t w = get_next_pivot();

    //sgchol::PrintOnDestructTimer inner_loop_timer("dense_matrix_cholesky inner loop");

    // set the suggested chunk size for the BLAS level 3 inner loop
    const size_t suggested_chunk_size = 64;

    // process pivots until the biggest diagonal is less than the tolerance
    size_t last_chunk_end = 0;
    while (diag.at(w) > tol) {

        //std::cout << "    col " << std::setw(2) << cfc << " taken from original col " << std::setw(2) << new_ordering.at(w) << std::endl;

        // count this cholesky factor
        cfc++;

        // store the original index of the chosen pivot
        oci.at(cfc-1) = new_ordering.at(w);

        // Swap columns and rows so that the next pivot is in the right place.
        // The pivot is now the next index after the previous pivots.
        w = swap_to_next(w);
        
        // update the new pivot column
        {
            //inner_loop_timer.toggle();

            // First, subtract off the effects of previous pivots that have
            // not yet been used to update the current pivot.
            {

                // non BLAS version using loops (we keep it here for reference)
                //for (size_t k = last_chunk_end; k < w; k++) {
                //    # pragma omp parallel for
                //    for (size_t i = w; i < n; i++) {
                //        A.at(i + w * n) -= A.at(i + k * n) * A.at(w + k * n);
                //    }
                //}

                // Determine how many multiply-adds this gemm will do (used to choose serial vs parallel BLAS).
                const size_t gemm_multadds = (n - w) * (w - last_chunk_end);

                // BLAS version
                if ( gemm_multadds >= min_multadds_for_gemm )
                         sgchol::blas::dgemm('N', 'T', n - w, 1, w - last_chunk_end,
                                             -1.0, A.data() + w + last_chunk_end * n, n,
                                                   A.data() + w + last_chunk_end * n, n,
                                             1.0, A.data() + w + w * n, n);
                else
                    sgchol::blas::ser::dgemm('N', 'T', n - w, 1, w - last_chunk_end,
                                             -1.0, A.data() + w + last_chunk_end * n, n,
                                                   A.data() + w + last_chunk_end * n, n,
                                             1.0, A.data() + w + w * n, n);

            }

            // Next, zero out the part of the column that the Cholesky
            // factorization is going to zero out anyway.
            std::fill(A.begin() + w * n, A.begin() + w * n + w, 0.0);
            //for (size_t i = 0; i < w; i++) { // can be done with std::fill
            //    A.at(i + w * n) = 0.0;
            //}

            // Finally, divide the remainder of the column by
            // the square root of its diagonal entry
            const double sqrt_diag = std::sqrt(diag.at(w));
            sgchol::blas::ser::dscal(n - w, 1.0 / sqrt_diag, A.data() + w + w * n, 1);
            //for (size_t i = w; i < n; i++) { // can be done with dscal
            //    A.at(i + w * n) /= sqrt_diag;
            //}

            //inner_loop_timer.toggle();
        }

        // store the largest-in-column value
        lic.at(w) = A.at(w + w * n);

        // update the diagonal
        diag.at(w) = 0.0;
        for (size_t i = w + 1; i < n; i++) {
            diag.at(i) -= A.at(i + w * n) * A.at(i + w * n);
        }

        // When we reach the end of a chunk, update the remaining columns together.
        // This is the "inner loop".
        if ( (w + 1) - last_chunk_end == suggested_chunk_size ) {
            //inner_loop_timer.toggle();

            // non BLAS version using loops (we keep it here for reference)
            //# pragma omp parallel for
            //for (size_t j = w + 1; j < n; j++) {
            //    for (size_t k = last_chunk_end; k < w + 1; k++) {
            //        for (size_t i = w + 1; i < n; i++) {
            //            A.at(i + j * n) -= A.at(i + k * n) * A.at(j + k * n);
            //        }
            //    }
            //}

            // Determine how many multiply-adds this gemm will do (used to choose serial vs parallel BLAS).
            const size_t gemm_multadds = (n - (w + 1)) * (n - (w + 1)) * suggested_chunk_size;

            // BLAS version
            if ( gemm_multadds >= min_multadds_for_gemm )
                     sgchol::blas::dgemm('N', 'T', n - (w + 1), n - (w + 1), suggested_chunk_size,
                                         -1.0, A.data() + (w + 1) + last_chunk_end * n, n,
                                               A.data() + (w + 1) + last_chunk_end * n, n,
                                         1.0, A.data() + (w + 1) + (w + 1) * n, n);
            else
                sgchol::blas::ser::dgemm('N', 'T', n - (w + 1), n - (w + 1), suggested_chunk_size,
                                         -1.0, A.data() + (w + 1) + last_chunk_end * n, n,
                                               A.data() + (w + 1) + last_chunk_end * n, n,
                                         1.0, A.data() + (w + 1) + (w + 1) * n, n);

            // update the last chunk end
            last_chunk_end = w + 1;

            //inner_loop_timer.toggle();
        }

        // if we have used all possible pivots, we are done
        if (cfc == n) {
            break;
        }

        // get the next pivot
        w = get_next_pivot();

    }

    // check that we didn't get too many cholesky factors
    if ( cfc > n ) {
        std::cerr << "dense_matrix_cholesky: too many cholesky factors" << std::endl;
        throw std::runtime_error("dense_matrix_cholesky: too many cholesky factors");
    }

    // check that we have the expected number of oci values filled so far
    if ( std::count(oci.begin(), oci.end(), oci_flag) != n - cfc ) {
        std::cerr << "dense_matrix_cholesky: wrong number of oci values filled so far" << std::endl;
        throw std::runtime_error("dense_matrix_cholesky: wrong number of oci values filled so far");
    }
    if ( std::count(oci.begin()+cfc, oci.end(), oci_flag) != n - cfc ) {
        std::cerr << "dense_matrix_cholesky: wrong number of oci values left to assign" << std::endl;
        throw std::runtime_error("dense_matrix_cholesky: wrong number of oci values left to assign");
    }

    // finish assigning the original column indices
    for (size_t i = cfc; i < n; i++) {
        oci.at(i) = new_ordering.at(i);
    }

    //std::cout << "\nCol order changed to: ";
    //for (size_t i = 0; i < n; i++) {
    //    std::cout << " " << oci.at(i);
    //}
    //std::cout << "\n" << std::endl;

    // If we don't want the rows to be reordered, then we need to undo
    // their reordering.  We can use the no-longer-needed diag as workspace.
    if (!reorder_rows) {
        for (size_t j = 0; j < cfc; j++) {
            for (size_t i = 0; i < n; i++) {
                diag.at(new_ordering.at(i)) = A.at(i + j * n);
            }
            std::copy(diag.begin(), diag.end(), A.begin() + j * n);
        }
    }

    // make sure the rest of the matrix is hard zeros
    std::fill(A.begin() + n * cfc, A.end(), 0.0);

    // return the number of cholesky factors (which is the # of nonzero columns in the output)
    return cfc;

}
