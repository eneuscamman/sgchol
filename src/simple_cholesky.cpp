#include <iostream>
#include <iomanip>
#include <numeric>
#include <algorithm>
#include <cmath>
#include <set>
#include <omp.h>
#include "simple_cholesky.hpp"
#include "utilities.hpp"

/**
 * @brief Computes the Cholesky decomposition of the two-electron integrals provided by the integral engine.
 * 
 *  Note that this implementation is not optimized for performance. It is intended to act as a check.
 * 
 *  The resulting chol_factors can be used to re-build the dense two-electron integral "matrix" as shown here.
 *  Of course, in practice, it is preferrable to work with the cholesky factors using BLAS.
 * 
 *    std::vector<double> cf;
 *    const double tol = 1.0e-6;
 *    const size_t nfac = sgchol::simple_chol(engine, cf, tol);
 *    const size_t m = engine->nao(); // number of atomic orbitals
 *    std::vector<double> dense_integrals(m*m*m*m, 0.0);
 *    for (size_t i = 0; i < nfac; i++)
 *      for (size_t s = 0; s < m; s++)
 *        for (size_t r = 0; r < m; r++)
 *          for (size_t q = 0; q < m; q++)
 *            for (size_t p = 0; p < m; p++)
 *              dense_integrals.at(p + m*q + m*m*r + m*m*m*s) += cf.at(m*m*i + p + m*q) * cf.at(m*m*i + r + m*s);
 * 
 * @param engine A pointer to the integral engine.
 * @param chol_factors On exit, the Cholesky factors.
 * @param tol Cholesky-approximated two-electron integral values should be accurate to within tol.
 * @param verbose Optional argument.  Whether to print more details.  Default is false.
 * @param pivots Optional argument.  If provided, these indices will be used as pivots.
 * @return The number of Cholesky factors.
 */
size_t sgchol::simple_chol(sgchol::IntEngineBase * engine, std::vector<double> & chol_factors, const double tol, const bool verbose,
                           const std::vector<size_t> & pivots) {

    std::cout << std::endl;
    std::cout << "Performing simple Cholesky decomposition of the ERIs with tol = "
              << std::scientific << std::setprecision(4) << tol << std::endl << std::endl;
    
    // perform engine initialization for each thread
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        engine->initialize_for_thread(tid);
        #pragma omp barrier
        if (verbose && tid == 0) {
            std::cout << "Using " << nthreads << " threads" << std::endl << std::endl;
        }
    }

    // get number of AOs
    const size_t nao = engine->nao();

    // get number of shells
    const size_t nshell = engine->nshell();

    // get the dimension of the two electron integral "matrix"
    const size_t n = nao * nao;

    // get some space to hold Cholesky factors (we'll expand this later as needed)
    std::vector<double> working_factors(10 * n);

    // start a count of how many Cholesky factors we have
    size_t nfac = 0;

    // get shell starts and stops
    std::vector<size_t> shell_strts, shell_stops;
    engine->get_shell_starts_and_stops(shell_strts, shell_stops);

    // get a vector that maps AO indices to their shells
    const auto ao2shell = engine->get_ao_to_shell_map();

    // get a set containing the provided pivots
    std::set<size_t> pivot_set(pivots.begin(), pivots.end());
    if ( pivot_set.size() != pivots.size() ) {
        std::cerr << "Error in simple_chol: provided pivots contain duplicates" << std::endl;
        throw std::runtime_error("Error in simple_chol: provided pivots contain duplicates");
    }

    // get a vector of shell pairs
    std::vector<std::pair<size_t,size_t> > shell_pairs;
    for (size_t i = 0; i < nshell; i++) {
        for (size_t j = 0; j < nshell; j++) {
            shell_pairs.push_back(std::make_pair(i, j));
        }
    }
    
    if (verbose) {
        std::cout << "Dimension of the ERI \"matrix\" is " << n << std::endl << std::endl;
    }

    // initialize the diagonal values
    std::vector<double> diagonal(n, 0.0);
    std::vector<size_t> diag_to_fill(n, 1);
    #pragma omp parallel
    {
        std::vector<double> integral_block;
        auto tss = sgchol::thread_start_stop(shell_pairs.size(), omp_get_thread_num(), omp_get_num_threads());
        for (size_t i = tss.first; i < tss.second; i++) {
            const size_t s1 = shell_pairs.at(i).first;
            const size_t s2 = shell_pairs.at(i).second;
            engine->fill_block(s1, s2, s1, s2, integral_block);
            //                  p,  q,  p,  q
            //                  p,  q,  r,  s
            const size_t pstart = shell_strts.at(s1);
            const size_t qstart = shell_strts.at(s2);
            const size_t pstop = shell_stops.at(s1);
            const size_t qstop = shell_stops.at(s2);
            const size_t pstride = 1;
            const size_t qstride = pstride * ( shell_stops.at(s1) - shell_strts.at(s1) );
            const size_t rstride = qstride * ( shell_stops.at(s2) - shell_strts.at(s2) );
            const size_t sstride = rstride * ( shell_stops.at(s1) - shell_strts.at(s1) );
            for (size_t q = qstart; q < qstop; q++) {
                for (size_t p = pstart; p < pstop; p++) {
                    diagonal.at(p + nao * q) = integral_block.at(   (p-pstart) * pstride
                                                                  + (q-qstart) * qstride
                                                                  + (p-pstart) * rstride
                                                                  + (q-qstart) * sstride );
                    diag_to_fill.at(p + nao * q) = 0;
                }
            }
        }
    }
    if ( std::accumulate(diag_to_fill.begin(), diag_to_fill.end(), size_t(0)) > size_t(0) ) {
        std::cerr << "Error in simple_chol: failed to fill all diagonal elements" << std::endl;
        throw std::runtime_error("Error in simple_chol: failed to fill all diagonal elements");
    }

    // set up a vector to hold the indices of the diagonal elements we have used
    std::vector<size_t> used_pivots;

    // create a function that finds the next diagonal element to use
    auto get_next_pivot = [&] (size_t & p, double & d, double & maxd) {
        p = n + 4;
        d = -1.0;
        maxd = -1.0;
        // if the user didn't provide pivots to use, then search all of them
        if ( pivots.empty() ) {
            for (size_t i = 0; i < n; i++) {
                if (diagonal.at(i) > d) {
                    d = diagonal.at(i);
                    maxd = d;
                    p = i;
                }
            }
        // otherwise, choose from the provided pivots (but also find the maximum diagonal)
        } else {
            if (pivot_set.empty()) {
                std::cerr << "Error in simple_chol: pivot_set is empty in get_next_pivot" << std::endl;
                throw std::runtime_error("Error in simple_chol: pivot_set is empty in get_next_pivot");
            }
            for (auto it = pivot_set.begin(); it != pivot_set.end(); it++) {
                if (*it >= n) {
                    std::cerr << "Error in simple_chol: provided pivot " << *it << " is out of range" << std::endl;
                    throw std::runtime_error("Error in simple_chol: provided pivot is out of range");
                }
                if (diagonal.at(*it) > d) {
                    d = diagonal.at(*it);
                    p = *it;
                }
            }
            for (size_t i = 0; i < n; i++) {
                if (diagonal.at(i) > maxd) {
                    maxd = diagonal.at(i);
                }
            }
            pivot_set.erase(p);
        }
        // ensure that the values got set
        if ( p == n + 4 ) {
            std::cerr << "Error in simple_chol: p is still the flag value n + 4" << std::endl;
            throw std::runtime_error("Error in simple_chol: p is still the flag value n + 4");
        }
        if ( d == -1.0 ) {
            std::cerr << "Error in simple_chol: d is still the flag value -1.0" << std::endl;
            throw std::runtime_error("Error in simple_chol: d is still the flag value -1.0");
        }
        if ( maxd == -1.0 ) {
            std::cerr << "Error in simple_chol: maxd is still the flag value -1.0" << std::endl;
            throw std::runtime_error("Error in simple_chol: maxd is still the flag value -1.0");
        }
    };

    // one by one, calculate the cholesky factors
    const bool use_at = true;
    //size_t max_diag_index = sgchol::threaded_argmax(diagonal, use_at);
    //double max_diagonal = diagonal.at(max_diag_index);
    size_t chosen_diag_index;
    double max_diagonal, chosen_diagonal;
    get_next_pivot(chosen_diag_index, chosen_diagonal, max_diagonal);
    while ( max_diagonal >= tol ) {

        // Get the AO indices for the next Cholesky factor.
        const size_t new_fac_p = chosen_diag_index % nao;
        const size_t new_fac_q = chosen_diag_index / nao;

        // get the shell indices for the next Cholesky factor
        const size_t new_fac_pshell = ao2shell.at(new_fac_p);
        const size_t new_fac_qshell = ao2shell.at(new_fac_q);

        if (verbose) {
            std::cout << "adding Cholesky factor " << std::setw(6) << (nfac+1) << "."
                    << "     p = " << std::setw(4) << new_fac_p
                    << "     q = " << std::setw(4) << new_fac_q
                    << "     max_diagonal = " << std::scientific << std::setprecision(4) << max_diagonal << std::endl;
        }

        // initialize the new Cholesky factor as the column of the two electron integral "matrix"
        #pragma omp parallel
        {
            std::vector<double> integral_block;
            auto tss = sgchol::thread_start_stop(shell_pairs.size(), omp_get_thread_num(), omp_get_num_threads());
            for (size_t i = tss.first; i < tss.second; i++) {
                const size_t s1 = new_fac_pshell;
                const size_t s2 = new_fac_qshell;
                const size_t s3 = shell_pairs.at(i).first;
                const size_t s4 = shell_pairs.at(i).second;
                engine->fill_block(s1, s2, s3, s4, integral_block);
                //                  p,  q,  r,  s
                const size_t pstart = shell_strts.at(s1);
                const size_t qstart = shell_strts.at(s2);
                const size_t rstart = shell_strts.at(s3);
                const size_t sstart = shell_strts.at(s4);
                const size_t  rstop = shell_stops.at(s3);
                const size_t  sstop = shell_stops.at(s4);
                const size_t p = new_fac_p;
                const size_t q = new_fac_q;
                const size_t pstride = 1;
                const size_t qstride = pstride * ( shell_stops.at(s1) - shell_strts.at(s1) );
                const size_t rstride = qstride * ( shell_stops.at(s2) - shell_strts.at(s2) );
                const size_t sstride = rstride * ( shell_stops.at(s3) - shell_strts.at(s3) );
                for (size_t s = sstart; s < sstop; s++) {
                    for (size_t r = rstart; r < rstop; r++) {
                        working_factors.at( n*nfac + r + nao * s) = integral_block.at(   (p-pstart) * pstride
                                                                                       + (q-qstart) * qstride
                                                                                       + (r-rstart) * rstride
                                                                                       + (s-sstart) * sstride );
                    }
                }
            }
        }

        // account for previous Cholesky factors
        for (size_t i = 0; i < nfac; i++) {
            for (size_t pq = 0; pq < n; pq++) {
                working_factors.at(n*nfac + pq) -= working_factors.at(n*i + pq) * working_factors.at(n*i + chosen_diag_index);
            }
        }

        // scale the new Cholesky factor by the sqrt of the diagonal element
        const double diag_sqrt = std::sqrt(chosen_diagonal);
        for (size_t pq = 0; pq < n; pq++) {
            working_factors.at(n*nfac + pq) /= diag_sqrt;
        }
        
        // remember the pivot index
        used_pivots.push_back(chosen_diag_index);

        // update the diagonal
        max_diagonal = -1.0;
        for (size_t pq = 0; pq < n; pq++) {
            diagonal.at(pq) -= std::pow(working_factors.at(n*nfac + pq), 2.0);
            max_diagonal = std::max(max_diagonal, diagonal.at(pq));
        }

        // increment the count of Cholesky factors
        nfac++;

        // we are done if the max_diagonal is less than the tolerance
        if (max_diagonal < tol) {
            break;
        }

        // if we were provided pivots and have used all of them, we have to stop
        if ( pivots.size() > 0 && used_pivots.size() == pivots.size() ) {
            std::cout << std::endl;
            std::cout << "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!" << std::endl;
            std::cout << "!!!!!!!!!!!  WARNING  !!!!!!!!!!!" << std::endl;
            std::cout << "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!" << std::endl << std::endl;
            std::cout << "We have used all provided pivots and are stopping." << std::endl;
            std::cout << "However, we did not meet the tolerance threshold:" << std::endl << std::endl;
            std::cout << " next max_diagonal = " << std::scientific << std::setprecision(4) << max_diagonal << std::endl;
            std::cout << "               tol = " << std::scientific << std::setprecision(4) << tol << std::endl;
            break;
        } else if ( pivots.size() > 0 && used_pivots.size() > pivots.size() ) {
            std::cerr << "Error in simple_chol: used_pivots.size() > pivots.size()" << std::endl;
            throw std::runtime_error("Error in simple_chol: used_pivots.size() > pivots.size()");
        }

        // get more space if we need it
        if (n*nfac == working_factors.size()) {
            working_factors.resize(working_factors.size() + 10 * n, 0.0);
        } else if (n*nfac > working_factors.size()) {
            std::cerr << "Error in simple_chol: n*nfac = " << (n*nfac)
                      << " but working_factors.size() = " << working_factors.size() << std::endl;
            throw std::runtime_error("Error in simple_chol: n*nfac > working_factors.size()");
        }

        // get the next diagonal element to use
        get_next_pivot(chosen_diag_index, chosen_diagonal, max_diagonal);
        if (max_diagonal < 0.0) {
            std::cerr << "Error in simple_chol: max_diagonal is negative with value " << max_diagonal << std::endl;
            throw std::runtime_error("Error in simple_chol: max_diagonal is negative");
        }
        if (chosen_diagonal < 0.0) {
            std::cerr << "Error in simple_chol: chosen_diagonal is negative with value " << chosen_diagonal << std::endl;
            throw std::runtime_error("Error in simple_chol: chosen_diagonal is negative");
        }

    } // end loop that adds Cholesky factors

    if (verbose && max_diagonal < tol) {
        std::cout << std::endl;
        std::cout << "We have met the tolerance threshold:" << std::endl << std::endl;
        std::cout << " next max_diagonal = " << std::scientific << std::setprecision(4) << max_diagonal << std::endl;
        std::cout << "               tol = " << std::scientific << std::setprecision(4) << tol << std::endl;
    } else if (verbose) {
        std::cout << std::endl;
        std::cout << "We have not met the tolerance threshold:" << std::endl << std::endl;
        std::cout << " next max_diagonal = " << std::scientific << std::setprecision(4) << max_diagonal << std::endl;
        std::cout << "               tol = " << std::scientific << std::setprecision(4) << tol << std::endl;
    }

    // copy the Cholesky factors to the output vector
    chol_factors.resize(n*nfac);
    std::copy(working_factors.begin(), working_factors.begin() + n*nfac, chol_factors.begin());

    // perform engine finalization for each thread
    #pragma omp parallel
    {
        engine->finalize_for_thread(omp_get_thread_num());
    }

    if (verbose) {
        std::cout << std::endl;
    }

    // return the number of Cholesky factors
    return nfac;

}
