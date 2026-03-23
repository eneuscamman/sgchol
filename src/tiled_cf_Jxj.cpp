#include <iostream>
#include <iomanip>
#include <vector>
#include <set>
#include <memory>
#include <cstdlib>
#include <utility>
#include <string>
#include <algorithm>
#include <numeric>
#include <omp.h>
#include "tiled_cf.hpp"
#include "element_handling.hpp"
#include "batched_cholesky.hpp"
#include "utilities.hpp"
#include "blas_interface.hpp"

namespace sgchol {

/**
 * @brief Constructs a TiledCholFacJxj object.
 *
 * @param LJxy The TiledCholFacJxy object, which holds the tiles of the sparse L^{J}_{x,y} matrix.
 * @param mocoeff The MO coefficients in column-major order.  Each column is an MO.  The rows range over the AOs.
 */
TiledCholFacJxj::TiledCholFacJxj(const TiledCholFacJxy & LJxy, const std::vector<double> & mocoeff)
: TiledCholFacBase(LJxy)
{

    // get the number of AOs
    const size_t n = nao();

    // make sure the number of MO coefficients makes sense
    if ( mocoeff.size() % n != 0 ) {
        std::cerr << "Problem in TiledCholFacJxj constructor: size of mocoeff should be a multiple of the # of AOs." << std::endl;
        throw std::runtime_error("Problem in TiledCholFacJxj constructor: size of mocoeff should be a multiple of the # of AOs.");
    }

    // set the number of local MOs
    m_nmo = mocoeff.size() / n;

    // get the largest magnitude of the MO coefficients
    double max_mocoeff = 0.0;
    for (size_t i = 0; i < mocoeff.size(); i++) {
        max_mocoeff = std::max(max_mocoeff, std::abs(mocoeff.at(i)));
    }

    // get a flag value for uninitialized MO coefficients
    const double val_flag = 10.0 * max_mocoeff + 10.0;

    // reorder the MO coefficients to match the AO ordering set by the tile groups
    std::vector<double> reordered_mocoeff(mocoeff.size(), val_flag);
    #pragma omp parallel for
    for (size_t j = 0; j < m_nmo; j++) {
        for (size_t x = 0; x < m_ntg; x++) {
            size_t z = m_tg_ss.at(x);
            for ( auto p : m_tg_info.at(x) ) {
                for (size_t i = p.first; i < p.second; i++ ) {
                    reordered_mocoeff.at( (z++) + j * n ) = mocoeff.at( i + j * n );
                }
            }
            if ( z != m_tg_ss.at(x+1) ) {
                std::cerr << "Problem in TiledCholFacJxj constructor: bad count of AOs in tile group." << std::endl;
                throw std::runtime_error("Problem in TiledCholFacJxj constructor: bad count of AOs in tile group.");
            }
        }
        if ( std::any_of(reordered_mocoeff.begin() + j*n, reordered_mocoeff.begin() + (j+1)*n, [=](double x){ return x == val_flag; }) ) {
            std::cerr << "Problem in TiledCholFacJxj constructor: uninitialized MO coefficient." << std::endl;
            throw std::runtime_error("Problem in TiledCholFacJxj constructor: uninitialized MO coefficient.");
        }
    }

    // create an array of MO coefficient tiles
    std::vector<SparseTile> mo_coeff_tiles(m_ntg * m_nmo);
    #pragma omp parallel for
    for (size_t j = 0; j < m_nmo; j++) {
        const size_t cb = j;
        const size_t ce = j+1;
        for (size_t x = 0; x < m_ntg; x++) {
            const size_t rb = m_tg_ss.at(x);
            const size_t re = m_tg_ss.at(x+1);
            mo_coeff_tiles.at(x + j * m_ntg) = SparseTile(x, rb, re, j, cb, ce, reordered_mocoeff.data() + rb + cb * n);
        }
    }

    // prepare vectors to hold the local MO indices that are included in the resulting tiles
    m_jvals.resize(m_n_cf);
    for (size_t J = 0; J < m_n_cf; J++) {
        m_jvals.at(J).resize(m_ntg);
    }

    // prepare vectors to hold the resulting tiles
    m_tiles.resize(m_n_cf);
    for (size_t J = 0; J < m_n_cf; J++) {
        m_tiles.at(J).resize(m_ntg);
    }

    // prepare vectors to hold the x values that have above-threshold elements for each J and j
    m_x_in_Jj.resize(m_n_cf);
    for (size_t J = 0; J < m_n_cf; J++) {
        m_x_in_Jj.at(J).resize(m_nmo);
    }

    // perform a threaded loop over the cholesky factors
    size_t next_cf = 0;
    #pragma omp parallel
    {

        // try to stop BLAS from using too many threads
        sgchol::blas::limit_threads(1);

        // prepare work vectors
        std::vector<double> work;
        std::vector<std::pair<double,size_t> > s2end_vec;
        std::vector<size_t> keep_cols;
        std::vector<size_t> keep_jvls;
        std::vector<std::set<size_t> > x_in_Jj_sets(m_nmo);

        // loop over J, dividing among threads
        while (true) {

            // Check if we are done.  If so, break.  Otherwise, get the next J to work on.
            bool to_break = false;
            size_t J;
            #pragma omp critical
            {
                if (next_cf >= m_n_cf) {
                    to_break = true;
                } else {
                    J = next_cf++;
                }
            }
            if (to_break) {
                break;
            }

            // loop over the "x" tile groups
            for (size_t x = 0; x < m_ntg; x++) {

                // get a reference to the vector of "y" tiles for this J and x
                const std::vector<SparseTile> & ytiles = LJxy.ytile_view(J, x);

                // get a reference to the vector of local MO indices for this J and x
                std::vector<size_t> & jvalvec = m_jvals.at(J).at(x);
                if ( jvalvec.size() != 0 ) {
                    std::cerr << "Problem in TiledCholFacJxj constructor: jvalvec should be empty at this point." << std::endl;
                    throw std::runtime_error("Problem in TiledCholFacJxj constructor: jvalvec should be empty at this point.");
                }

                // loop over local MOs to find out which ones could give above-threshold contributions
                for (size_t j = 0; j < m_nmo; j++) {

                    // get the biggest norm1 accross all relevant parts of this MO's column
                    double big_mo_norm1 = 0.0;
                    for (const SparseTile & yt : ytiles) {
                        big_mo_norm1 = std::max( big_mo_norm1, mo_coeff_tiles.at( yt.tci() + j * m_ntg).norm1() );
                    }

                    // Determine if R^{J}_{x,j} could be above threshold.
                    // If it is not, then we move on to the next local MO.
                    {
                        double tot = 0.0;
                        for (size_t ii = 0; ii < ytiles.size() && tot < m_tol; ii++) {
                            const SparseTile & yt = ytiles.at(ii);
                            tot += yt.norm1() * mo_coeff_tiles.at( yt.tci() + j * m_ntg).norm1();
                            double tot_est = tot + double(ytiles.size() - ii - 1) * big_mo_norm1 * yt.norm1();
                            if ( tot_est < m_tol ) { // note we can do this because y tiles are sorted
                                tot = tot_est;
                                break;
                            }
                        }
                        if ( tot < m_tol ) {
                            continue;
                        }
                    }

                    // If it could be above-threshold, include this local MO in the output tile
                    jvalvec.push_back(j);

                }

                // nothing to do if there are no above-threshold local MOs
                if ( jvalvec.size() == 0 ) {
                    continue;
                }

                // prepare the output tile
                SparseTile & out_tile = m_tiles.at(J).at(x);
                {
                    const size_t cb = 0;
                    const size_t ce = jvalvec.size();
                    const size_t rb = m_tg_ss.at(x);
                    const size_t re = m_tg_ss.at(x+1);
                    out_tile = SparseTile(x, rb, re, 0, cb, ce);
                }

                // Determine which of the matmuls if any can be skipped while keeping the error below threshold.
                // The last nsmall elements of s2end_vec will mark the ones that we can skip.
                // The other elements of s2end_vec will mark the ones we need to do.
                const size_t nsmall = sgchol::smallest_to_end_with_sum_cap(ytiles, s2end_vec, m_tol,
                                                [&](const SparseTile & yt) {
                                                    double n1 = 0.0; // norm1 of the tile made from concatenated MO coefficient columns
                                                    for (size_t jj : jvalvec) // it's the max over the columns in question
                                                        n1 = std::max(n1, mo_coeff_tiles.at( yt.tci() + jj * m_ntg).norm1());
                                                    return yt.norm1() * n1; // upper bound on the norm1 of the matmul for this ytile
                                                });

                // One by one, prepare for and perform the matmuls that cannot be skipped.
                for (size_t qq = 0; qq < ytiles.size() - nsmall; qq++) {

                    // get the y tile to use in this matmul
                    const SparseTile & yt = ytiles.at(s2end_vec.at(qq).second);
                    
                    // size the work array to hold the right hand tile for the matmul
                    const size_t wrows = yt.ncols();
                    const size_t wcols = jvalvec.size();
                    if ( work.size() < wrows * wcols) {
                        work.resize( wrows * wcols );
                    }
                    
                    // fill the right-hand tile
                    for (size_t q = 0; q < wcols; q++) {
                        const SparseTile & tref = mo_coeff_tiles.at( yt.tci() + jvalvec.at(q) * m_ntg );
                        if ( tref.nrows() != wrows ) {
                            std::cerr << "Problem in TiledCholFacJxj constructor: MO tile rows differs from work array rows." << std::endl;
                            throw std::runtime_error("Problem in TiledCholFacJxj constructor: MO tile rows differs from work array rows.");
                        }
                        const double * const ptr = tref.data();
                        for (size_t p = 0; p < wrows; p++) {
                            work.at( p + q * wrows ) = ptr[p];
                        }
                    }

                    // double check dimensions
                    if ( out_tile.nrows() != yt.nrows() || out_tile.ncols() != wcols ) {
                        std::cerr << "Problem in TiledCholFacJxj constructor: output tile dimensions differ from expected." << std::endl;
                        throw std::runtime_error("Problem in TiledCholFacJxj constructor: output tile dimensions differ from expected.");
                    }
                    
                    // perform the matmul
                    sgchol::blas::dgemm('N', 'N', yt.nrows(), wcols, wrows,
                                        1.0,       yt.data(), yt.nrows(),
                                                 work.data(), wrows,
                                        1.0, out_tile.data(), out_tile.nrows() );

                }

                // determine which MOs' columns ended up above threshold
                if ( keep_cols.size() < jvalvec.size() ) {
                    keep_cols.resize(jvalvec.size());
                    keep_jvls.resize(jvalvec.size());
                }
                size_t nkeepcols = 0;
                const size_t noutr = out_tile.nrows();
                const size_t noutc = out_tile.ncols();
                for (size_t q = 0; q < noutc; q++) {
                    if ( out_tile.norm1_of_col(q) >= m_tol ) {
                        keep_jvls.at(nkeepcols  ) = jvalvec.at(q);
                        keep_cols.at(nkeepcols++) = q;
                    }
                }

                // if there are any MOs we can trim out, do so
                if ( nkeepcols < jvalvec.size() ) {
                    jvalvec.resize(nkeepcols);
                    std::copy(keep_jvls.begin(), keep_jvls.begin() + nkeepcols, jvalvec.begin());
                    SparseTile trimmed_tile(out_tile.tri(), out_tile.rowb(), out_tile.rowe(), 0, 0, nkeepcols);
                    for (size_t q = 0; q < nkeepcols; q++) {
                        const size_t qold = keep_cols.at(q);
                        std::copy(out_tile.data() + qold * noutr, out_tile.data() + (qold+1) * noutr, trimmed_tile.data() + q * noutr);
                    }
                    out_tile = trimmed_tile;
                }

                // evaluate the norm1 of the output tile
                out_tile.evaluate_norm1();

            } // end loop over x

            // determine which x values have above-threshold elements for this J and the different local MOs
            for (size_t j = 0; j < m_nmo; j++)
                x_in_Jj_sets.at(j).clear();
            for (size_t x = 0; x < m_ntg; x++)
                for (size_t j : m_jvals.at(J).at(x))
                    x_in_Jj_sets.at(j).insert(x);
            for (size_t j = 0; j < m_nmo; j++)
                m_x_in_Jj.at(J).at(j).assign(x_in_Jj_sets.at(j).begin(), x_in_Jj_sets.at(j).end());

        } // end parallel loop over J

        // remove the BLAS thread limit
        sgchol::blas::remove_thread_limit();

    } // end omp parallel

}

/**
 * @brief Finds the position of a given MO (Molecular Orbital) within the specified tile.
 *
 * Each tile's outermost index ranges over some MOs, but different tiles may have different MOs.
 * This function finds the position of MO j among the MOs in the R^{J}_{x,:} tile.
 *
 * @param j The index of the MO to find.
 * @param J The cholesky factor index.
 * @param x The AO tile group index.
 * @return The position of the MO within the tile.
 * @throws std::runtime_error if the MO is not found within the tile.
 */
size_t TiledCholFacJxj::find_mo_pos_in_tile(const size_t j, const size_t J, const size_t x) const {
    const std::vector<size_t> & jvals = m_jvals.at(J).at(x);
    size_t pos = 0;
    while ( jvals.at(pos) != j && pos < jvals.size() ) {
        pos++;
    }
    if ( pos == jvals.size() ) {
        std::cerr << "Problem in TiledCholFacJxj::find_mo_pos_in_tile: MO not found in tile." << std::endl;
        throw std::runtime_error("Problem in TiledCholFacJxj::find_mo_pos_in_tile: MO not found in tile.");
    }
    return pos;
}


/**
 * @brief Evaluates the exchange matrix K from the tiled R^{J}_{x,j} tensor.
 *
 * @param n The number of AOs.
 * @param Kmat Pointer to an array of length n * n where the exchange matrix is to be stored.
 */
void TiledCholFacJxj::evaluate_exchange_matrix_K(const size_t n, double * Kmat) const {

    // make sure the number of AOs matches
    if ( n != nao() ) {
        std::cerr << "Problem in TiledCholFacJxj::evaluate_exchange_matrix_K: mismatch between n and the number of AOs." << std::endl;
        throw std::runtime_error("Problem in TiledCholFacJxj::evaluate_exchange_matrix_K: mismatch between n and the number of AOs.");
    }

    // fill the K matrix with zeros
    const size_t nn = n * n;
    #pragma omp parallel for
    for (size_t i = 0; i < nn; i++) {
        Kmat[i] = 0.0;
    }

    // perform a threaded loop over the cholesky factors
    size_t next_cf = 0;
    #pragma omp parallel
    {

        // try to stop BLAS from using too many threads
        sgchol::blas::limit_threads(1);

        // prepare work vectors
        std::vector<double> work(nn, 0.0);

        // loop over J, dividing among threads
        while (true) {

            // Check if we are done.  If so, break.  Otherwise, get the next J to work on.
            bool to_break = false;
            size_t J;
            #pragma omp critical
            {
                if (next_cf >= m_n_cf) {
                    to_break = true;
                } else {
                    J = next_cf++;
                }
            }
            if (to_break) {
                break;
            }

            // loop over MOs
            for (size_t j = 0; j < m_nmo; j++) {

                // loop over right-index tile groups
                for (size_t qg : m_x_in_Jj.at(J).at(j)) {

                    // get the position of the jth MO in the R^{J}_{qg,j} tile
                    const size_t rjpos = find_mo_pos_in_tile(j, J, qg);

                    // get the start and stop of the right AO index (in the group-ordered AO index space)
                    const size_t qstart = m_tg_ss.at(qg);
                    const size_t qstop  = m_tg_ss.at(qg+1);

                    // get the pointer to the right tile data column
                    const double * rptr = m_tiles.at(J).at(qg).data() + rjpos * m_tiles.at(J).at(qg).nrows();

                    // loop over left-index tile groups
                    for (size_t pg : m_x_in_Jj.at(J).at(j)) {

                        // get the position of the jth MO in the R^{J}_{pg,j} tile
                        const size_t ljpos = find_mo_pos_in_tile(j, J, pg);

                        // get the start and stop of the left AO index (in the group-ordered AO index space)
                        const size_t pstart = m_tg_ss.at(pg);
                        const size_t pstop  = m_tg_ss.at(pg+1);

                        // get the pointer to the left tile data column
                        const double * lptr = m_tiles.at(J).at(pg).data() + ljpos * m_tiles.at(J).at(pg).nrows();

                        // add the contribution to the work matrix
                        for (size_t p = pstart; p < pstop; p++) { // should do this with an outer product blas call
                            for (size_t q = qstart; q < qstop; q++) {
                                work.at( p + q * n ) += lptr[p - pstart] * rptr[q - qstart];
                            }
                        }

                    } // end loop over pg

                } // end loop over qg

            } // end loop over j

        } // end parallel loop over J

        // NOTE: the addition to the K matrix here should be handled with an omp reduction

        // add this thread's contribution to the K matrix
        #pragma omp critical
        {
            //for (size_t i = 0; i < nn; i++) {
            //    Kmat[i] += work[i];
            //}
            //sgchol::blas::daxpy(nn, 1.0, work.data(), 1, Kmat, 1);
            for (size_t qg = 0; qg < m_ntg; qg++) {
                const size_t qstart = m_tg_ss.at(qg);
                const size_t qstop  = m_tg_ss.at(qg+1);
                for (size_t pg = 0; pg < m_ntg; pg++) {
                    const size_t pstart = m_tg_ss.at(pg);
                    const size_t pstop  = m_tg_ss.at(pg+1);
                    for (size_t q = qstart; q < qstop; q++) {
                        const size_t qq = m_ti2ao.at(qg).at(q-qstart);
                        for (size_t p = pstart; p < pstop; p++) {
                            const size_t pp = m_ti2ao.at(pg).at(p-pstart);
                            Kmat[pp + qq * n] += work.at(p + q * n);
                        }
                    }
                }
            }
        }

        // remove the BLAS thread limit
        sgchol::blas::remove_thread_limit();

    } // end omp parallel

}

} // end namespace sgchol
