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
#include "utilities.hpp"
#include "blas_interface.hpp"

namespace sgchol {

/**
 * @brief Constructs a TiledCholFacJJxxjj object.
 *
 * @param LJxy The TiledCholFacJJxxyy object, which holds the tiles of the sparse L^{J}_{x,y} matrix.
 * @param mocoeff On entry, the MO coefficients in column-major order with the original ordering (OO) of AOs.
 *                Each column is an MO.  The rows range over the AOs.
 *                On exit, the MO coefficients are reordered to match the tile group ordering (TGO).
 */
TiledCholFacJJxxjj::TiledCholFacJJxxjj(const TiledCholFacJJxxyy & LJxy, std::vector<double> & mocoeff)
: TiledCholFacJJBase(LJxy)
{

    // get the number of AOs
    const size_t n = m_aotg.nao();

    // make sure the number of MO coefficients makes sense
    if ( mocoeff.size() % n != 0 ) {
        std::cerr << "Problem in TiledCholFacJJxxjj constructor: size of mocoeff should be a multiple of the # of AOs." << std::endl;
        throw std::runtime_error("Problem in TiledCholFacJJxxjj constructor: size of mocoeff should be a multiple of the # of AOs.");
    }

    // set the number of MOs
    m_nmo = mocoeff.size() / n;
    if ( m_nmo == 0 ) {
        std::cerr << "Problem in TiledCholFacJJxxjj constructor: number of MOs is zero." << std::endl;
        throw std::runtime_error("Problem in TiledCholFacJJxxjj constructor: number of MOs is zero.");
    }

    // reorder the MO coefficients to match the AO ordering set by the tile groups
    std::vector<double> work0;
    m_aotg.mocoeff_OO_to_TGO(mocoeff, work0);
    std::copy(work0.begin(), work0.end(), mocoeff.begin());

    // create an array of MO coefficient tiles
    std::vector<SparseTile2DCC> mo_coeff_tiles(m_aotg.ntg() * m_nmo);
    #pragma omp parallel for
    for (size_t j = 0; j < m_nmo; j++) {
        const size_t jb = j;
        const size_t je = j+1;
        for (size_t xx = 0; xx < m_aotg.ntg(); xx++) {
            const size_t xb = m_aotg.TGO_beg(xx);
            const size_t xe = m_aotg.TGO_end(xx);
            mo_coeff_tiles.at(xx + j * m_aotg.ntg()) = SparseTile2DCC(xb, xe, jb, je, mocoeff.data() + xb + jb * n);
        }
    }

    // prepare vectors to hold the resulting tiles
    m_tiles.resize(m_JJend);
    for (size_t JJ = 0; JJ < m_JJend; JJ++) {
        m_tiles.at(JJ).resize(m_aotg.ntg());
    }

    // prepare vectors to hold the xx values that have above-threshold elements for each JJ and j
    m_xx_in_JJj.resize(m_JJend);
    for (size_t JJ = 0; JJ < m_JJend; JJ++) {
        m_xx_in_JJj.at(JJ).resize(m_nmo);
    }

    // prepare sets to track which j indices occur for each xx
    std::vector<std::set<size_t> > j_in_xx_sets_all_threads(m_aotg.ntg());

    // perform a threaded loop over the cholesky factors
    size_t next_JJ = 0;
    #pragma omp parallel
    {

        // get thread id
        const int tid = omp_get_thread_num();

        // try to stop BLAS from using too many threads
        sgchol::blas::limit_threads(1);

        // prepare work vectors
        std::vector<double> workvec;
        if (tid != 0)
            workvec.resize( m_aotg.max_AO_tile_len() * m_nmo );
        double * const work   = ( tid == 0 ? work0.data() : workvec.data() );
        const size_t worksize = ( tid == 0 ? work0.size() : workvec.size() );
        std::vector<std::pair<double,size_t> > s2end_vec;
        std::vector<size_t> keep_cols(m_nmo);
        std::vector<size_t> keep_jvls(m_nmo);
        std::vector<size_t> jvalvec(m_nmo);
        std::vector<std::set<size_t> > xx_in_JJj_sets(m_nmo);
        std::vector<std::set<size_t> > j_in_xx_sets(m_aotg.ntg());

        // loop over JJ, dividing among threads
        while (true) {

            // Check if we are done.  If so, break.  Otherwise, get the next cholesky chunk index.
            bool to_break = false;
            size_t JJ;
            #pragma omp critical
            {
                if (next_JJ >= m_JJend) {
                    to_break = true;
                } else {
                    JJ = next_JJ++;
                }
            }
            if (to_break) {
                break;
            }

            // loop over the "xx" tile groups
            for (size_t xx = 0; xx < m_aotg.ntg(); xx++) {

                // get a reference to the vector of "yy" tiles for this JJ and xx
                const std::vector<SparseTile3DCCC> & yytiles = LJxy.yytile_view(JJ, xx);

                // loop over MOs to find out which ones could give above-threshold contributions
                size_t njval = 0;
                for (size_t j = 0; j < m_nmo; j++) {

                    // get the biggest sum-down-the-column 1-norm across all relevant parts of this MO's column
                    double big_mo_norm1 = 0.0;
                    for (const SparseTile3DCCC & yyt : yytiles) {
                        const size_t yy = m_aotg.TGO_ao2tile(yyt.beg(2));
                        big_mo_norm1 = std::max( big_mo_norm1, mo_coeff_tiles.at( yy + j * m_aotg.ntg()).norm1(0) );
                    }

                    // Evalaute the norm estimate that tells if R^{J}_{xx,j} could be above threshold.
                    double tot = 0.0;
                    for (size_t q = 0; q < yytiles.size() && tot < m_tol; q++) {
                        const SparseTile3DCCC & yyt = yytiles.at(q);
                        const size_t yy = m_aotg.TGO_ao2tile(yyt.beg(2));
                        tot += yyt.norm1(1) * mo_coeff_tiles.at( yy + j * m_aotg.ntg()).norm1(0);
                        double tot_est = tot + double(yytiles.size() - q - 1) * yyt.norm1(1) * big_mo_norm1;
                        if ( tot_est < m_tol ) { // note we can do this because y tiles are sorted
                            tot = tot_est;
                            break;
                        }
                    }

                    // If it could be above-threshold, include this MO in the output tile
                    if ( tot >= m_tol ) {
                        jvalvec.at(njval++) = j;
                    }

                }

                // nothing to do if there are no above-threshold MOs
                if ( njval == 0 ) {
                    continue;
                }

                // prepare the output tile
                SparseTile3DCCN & out_tile = m_tiles.at(JJ).at(xx);
                {
                    const size_t Jb = JJ * m_Jchunksize;
                    const size_t Je = Jb + m_Jchunksize;
                    const size_t xb = m_aotg.TGO_beg(xx);
                    const size_t xe = m_aotg.TGO_end(xx);
                    out_tile = SparseTile3DCCN(Jb, Je, xb, xe, njval, jvalvec);
                }

                // Determine which of the matmuls if any can be skipped while keeping the error below threshold.
                // The last nsmall elements of s2end_vec will mark the ones that we can skip.
                // The other elements of s2end_vec will mark the ones we need to do.
                const size_t nsmall = sgchol::smallest_to_end_with_sum_cap(yytiles, s2end_vec, m_tol,
                        [&](const SparseTile3DCCC & yyt) {
                            const size_t yy = m_aotg.TGO_ao2tile(yyt.beg(2));
                            double n1 = 0.0; // norm1 of the tile made from concatenated MO coefficient columns
                            for (auto jit = jvalvec.begin(); jit != jvalvec.begin()+njval; jit++) // it's the max over the columns in question
                                n1 = std::max(n1, mo_coeff_tiles.at( yy + (*jit) * m_aotg.ntg()).norm1(0));
                            return yyt.norm1(1) * n1; // upper bound on the norm1 of the matmul for this ytile
                        });

                // One by one, prepare for and perform the matmuls that cannot be skipped.
                for (size_t qq = 0; qq < yytiles.size() - nsmall; qq++) {

                    // get the y tile to use in this matmul
                    const SparseTile3DCCC & yyt = yytiles.at(s2end_vec.at(qq).second);
                    const size_t yy = m_aotg.TGO_ao2tile(yyt.beg(2));
                    
                    // Get the number of rows and columns for the right-hand matrix in the matmul
                    // and ensure the work array is big enough to hold it.
                    const size_t wrows = yyt.len(2);
                    const size_t wcols = njval;
                    if ( worksize < wrows * wcols) {
                        std::cerr << "Problem in TiledCholFacJJxxjj constructor: work array is too small." << std::endl;
                        throw std::runtime_error("Problem in TiledCholFacJJxxjj constructor: work array is too small.");
                    }
                    
                    // fill the right-hand matrix
                    for (size_t q = 0; q < wcols; q++) {
                        const SparseTile2DCC & tref = mo_coeff_tiles.at( yy + jvalvec.at(q) * m_aotg.ntg() );
                        if ( tref.len(0) != wrows ) {
                            std::cerr << "Problem in TiledCholFacJJxxjj constructor: MO tile rows differs from right matrix rows." << std::endl;
                            throw std::runtime_error("Problem in TiledCholFacJJxxjj constructor: MO tile rows differs from right matrix rows.");
                        }
                        std::copy(tref.data(), tref.data() + wrows, work + q * wrows);
                    }

                    // double check dimensions
                    const size_t noutrows = yyt.len(0) * yyt.len(1);
                    if (    out_tile.len(0) != yyt.len(0) || out_tile.len(1) != yyt.len(1) || out_tile.len(2) != wcols
                         || yyt.len(0) != m_Jchunksize || yyt.len(2) != wrows || out_tile.size() != noutrows * wcols
                         || yyt.size() != noutrows * wrows ) {
                        std::cerr << "Problem in TiledCholFacJJxxjj constructor: dimensional problem in matmul setup." << std::endl;
                        throw std::runtime_error("Problem in TiledCholFacJJxxjj constructor: dimensional problem in matmul setup.");
                    }
                    
                    // perform the matmul
                    sgchol::blas::dgemm('N', 'N', noutrows, wcols, wrows,
                                        1.0,      yyt.data(), noutrows,
                                                        work, wrows,
                                        1.0, out_tile.data(), noutrows );

                }

                // determine which MOs' columns ended up above threshold
                if ( keep_cols.size() < njval ) {
                    std::cerr << "Problem in TiledCholFacJJxxjj constructor: keep_cols array is too small." << std::endl;
                    throw std::runtime_error("Problem in TiledCholFacJJxxjj constructor: keep_cols array is too small.");
                }
                if ( out_tile.len(2) != njval ) {
                    std::cerr << "Problem in TiledCholFacJJxxjj constructor: out_tile.len(2) is not what we expected." << std::endl;
                    throw std::runtime_error("Problem in TiledCholFacJJxxjj constructor: out_tile.len(2) is not what we expected.");
                }
                size_t nkeepcols = 0;
                const size_t noutr = out_tile.len(0) * out_tile.len(1);
                const size_t noutc = out_tile.len(2); // = njval
                for (size_t q = 0; q < noutc; q++) {
                    if ( out_tile.norm1_of_dim1_fixing_dim2(q) >= m_tol ) {
                        keep_jvls.at(nkeepcols  ) = jvalvec.at(q);
                        keep_cols.at(nkeepcols++) = q;
                    }
                }

                // if there are any MOs we can trim out, do so
                if ( nkeepcols < njval ) {
                    std::copy(keep_jvls.begin(), keep_jvls.begin() + nkeepcols, jvalvec.begin());
                    SparseTile3DCCN trimmed_tile(out_tile.beg(0), out_tile.end(0),
                                                 out_tile.beg(1), out_tile.end(1),
                                                 nkeepcols, keep_jvls);
                    for (size_t q = 0; q < nkeepcols; q++) {
                        const size_t qold = keep_cols.at(q);
                        std::copy(out_tile.data() + qold * noutr, out_tile.data() + (qold+1) * noutr, trimmed_tile.data() + q * noutr);
                    }
                    out_tile = trimmed_tile;
                }

                // have the output tile evaluate its 1-norms
                out_tile.evaluate_1norms();

            } // end loop over xx

            // determine which xx tiles have above-threshold elements for this JJ and the different MOs
            for (size_t j = 0; j < m_nmo; j++)
                xx_in_JJj_sets.at(j).clear();
            for (size_t xx = 0; xx < m_aotg.ntg(); xx++)
                for (size_t j : m_tiles.at(JJ).at(xx).right_indices())
                    xx_in_JJj_sets.at(j).insert(xx);
            for (size_t j = 0; j < m_nmo; j++)
                m_xx_in_JJj.at(JJ).at(j).assign(xx_in_JJj_sets.at(j).begin(), xx_in_JJj_sets.at(j).end());

            // add any j indices to the sets tracking which MO indices occur for each xx
            for (size_t xx = 0; xx < m_aotg.ntg(); xx++)
                for (size_t j : m_tiles.at(JJ).at(xx).right_indices())
                    j_in_xx_sets.at(xx).insert(j);

        } // end parallel loop over JJ

        // have each thread add any j indices to the sets tracking which MO indices occur for each xx
        #pragma omp critical
        {
            for (size_t xx = 0; xx < m_aotg.ntg(); xx++)
                for (size_t j : j_in_xx_sets.at(xx))
                    j_in_xx_sets_all_threads.at(xx).insert(j);
        }

        // remove the BLAS thread limit
        sgchol::blas::remove_thread_limit();

    } // end omp parallel

    // Things we need to track about which MOs are associated with which xx values and which tiles.
    //   1. How many MOs are associated with each xx value.
    //   2. A list of which MOs are associated with each xx value.
    //   3. The positions of individual {JJ,xx} tiles' MOs within these lists.
    // This can all be tracked within one large array of size_t values.

    // Get number of storage elements needed for tracking the number of MOs associated with each xx value.
    const size_t one_plus_ntg = 1 + m_aotg.ntg();
    
    // Get number of storage elements needed for tracking which MOs are associated with each xx value.
    const size_t n_elems_for_j_in_xx = std::accumulate(j_in_xx_sets_all_threads.begin(), j_in_xx_sets_all_threads.end(), 0,
                                                [](size_t sum, const std::set<size_t> & s) { return sum + s.size(); });

    // Get number of storage elements needed for tracking the positions of individual {JJ,xx} tiles' MOs within the MO lists.
    // Also set the aux_pos values for each tile so that we can look these positions up later.
    size_t n_jpos_for_JJ_xx_elems = 0;
    for (size_t JJ = 0; JJ < m_JJend; JJ++) {
        for (size_t xx = 0; xx < m_aotg.ntg(); xx++) {
            SparseTile3DCCN & tile = m_tiles.at(JJ).at(xx);
            tile.set_aux_pos(n_jpos_for_JJ_xx_elems + one_plus_ntg + n_elems_for_j_in_xx);
            n_jpos_for_JJ_xx_elems += 1 + tile.right_indices().size();
        }
    }

    // Allocate storage for the information about which MOs are associated with which xx values.
    m_j_info_array.assign(one_plus_ntg + n_elems_for_j_in_xx + n_jpos_for_JJ_xx_elems, 0);

    // Store cumulative counts of MOs associated with each xx value.
    m_j_info_array.at(0) = 0;
    for (size_t xx = 0; xx < m_aotg.ntg(); xx++) {
        m_j_info_array.at(xx+1) = j_in_xx_sets_all_threads.at(xx).size() + m_j_info_array.at(xx);
    }

    // Store the lists of MOs associated with each xx value and check that the counts are correct.
    size_t pos = one_plus_ntg;
    for (size_t xx = 0; xx < m_aotg.ntg(); xx++) {
        if (m_j_info_array.data() + pos != jlist_for_tile_group_beg(xx)) {
            std::cerr << "Problem in TiledCholFacJJxxjj constructor: jlist_for_tile_group_beg is not what we expected." << std::endl;
            throw std::runtime_error("Problem in TiledCholFacJJxxjj constructor: jlist_for_tile_group_beg is not what we expected.");
        }
        for (size_t j : j_in_xx_sets_all_threads.at(xx)) {
            m_j_info_array.at(pos++) = j;
        }
        if (m_j_info_array.data() + pos != jlist_for_tile_group_end(xx)) {
            std::cerr << "Problem in TiledCholFacJJxxjj constructor: jlist_for_tile_group_end is not what we expected." << std::endl;
            throw std::runtime_error("Problem in TiledCholFacJJxxjj constructor: jlist_for_tile_group_end is not what we expected.");
        }
        if (jlist_for_tile_group_end(xx) - jlist_for_tile_group_beg(xx) != nmo_related_to_tile_group(xx)) {
            std::cerr << "Problem in TiledCholFacJJxxjj constructor: nmo_related_to_tile_group is not what we expected." << std::endl;
            throw std::runtime_error("Problem in TiledCholFacJJxxjj constructor: nmo_related_to_tile_group is not what we expected.");
        }
    }
    if (pos != one_plus_ntg + n_elems_for_j_in_xx) {
        std::cerr << "Problem in TiledCholFacJJxxjj constructor: pos != one_plus_ntg + n_elems_for_j_in_xx." << std::endl;
        throw std::runtime_error("Problem in TiledCholFacJJxxjj constructor: pos != one_plus_ntg + n_elems_for_j_in_xx.");
    }

    // For each tile, store the positions of its MOs within the lists of MOs associated with each xx value.
    for (size_t JJ = 0; JJ < m_JJend; JJ++) {
        for (size_t xx = 0; xx < m_aotg.ntg(); xx++) {
            const SparseTile3DCCN & tile = tile_view(JJ, xx);
            if ( pos != tile.get_aux_pos() ) {
                std::cerr << "Problem in TiledCholFacJJxxjj constructor: pos != tile.get_aux_pos()." << std::endl;
                throw std::runtime_error("Problem in TiledCholFacJJxxjj constructor: pos != tile.get_aux_pos().");
            }
            m_j_info_array.at(pos++) = tile.right_indices().size();
            const size_t * const jlist = jlist_for_tile_group_beg(xx);
            size_t q = 0;
            const size_t qend = nmo_related_to_tile_group(xx);
            for (size_t j : tile.right_indices()) {
                while ( q != qend && jlist[q] != j ) { q++; }
                if ( q == qend ) {
                    std::cerr << "Problem in TiledCholFacJJxxjj constructor: MO not found in tile group during loop over q." << std::endl;
                    throw std::runtime_error("Problem in TiledCholFacJJxxjj constructor: MO not found in tile group during loop over q.");
                }
                m_j_info_array.at(pos++) = q;
            }
        }
    }
    if (pos != m_j_info_array.size()) {
        std::cerr << "Problem in TiledCholFacJJxxjj constructor: pos != m_j_info_array.size()." << std::endl;
        throw std::runtime_error("Problem in TiledCholFacJJxxjj constructor: pos != m_j_info_array.size().");
    }

}

/**
 * @brief Finds the position of a given MO (Molecular Orbital) within the specified tile.
 *
 * Each tile's outermost index ranges over some MOs, but different tiles may have different MOs.
 * This function finds the position of MO j among the MOs in the R^{J}_{x,:} tile.
 *
 * @param j The index of the MO to find.
 * @param JJ The index specifying which chunk of cholesky factors the tile is for.
 * @param xx The AO tile group index.
 * @return The position of the MO within the tile.
 * @throws std::runtime_error if the MO is not found within the tile.
 */
size_t TiledCholFacJJxxjj::find_mo_pos_in_tile(const size_t j, const size_t JJ, const size_t xx) const {
    const std::vector<size_t> & jvals = m_tiles.at(JJ).at(xx).right_indices(); //m_jvals.at(JJ).at(xx);
    size_t pos = 0;
    while ( jvals.at(pos) != j && pos < jvals.size() ) {
        pos++;
    }
    if ( pos == jvals.size() ) {
        std::cerr << "Problem in TiledCholFacJJxxjj::find_mo_pos_in_tile: MO not found in tile." << std::endl;
        throw std::runtime_error("Problem in TiledCholFacJJxxjj::find_mo_pos_in_tile: MO not found in tile.");
    }
    return pos;
}

/**
 * @brief Evaluates the exchange matrix K from the tiled R^{J}_{x,j} tensor.
 *
 * @param n The number of AOs.
 * @param Kmat Pointer to an array of length n * n where the exchange matrix is to be stored.
 */
void TiledCholFacJJxxjj::evaluate_exchange_matrix_K(const size_t n, double * Kmat) const {

    // make sure the number of AOs matches
    if ( n != m_aotg.nao() ) {
        std::cerr << "Problem in TiledCholFacJJxxjj::evaluate_exchange_matrix_K: mismatch between n and the number of AOs." << std::endl;
        throw std::runtime_error("Problem in TiledCholFacJJxxjj::evaluate_exchange_matrix_K: mismatch between n and the number of AOs.");
    }

    // fill the K matrix with zeros
    const size_t nn = n * n;
    #pragma omp parallel for
    for (size_t i = 0; i < nn; i++) {
        Kmat[i] = 0.0;
    }

    // perform a threaded loop over the cholesky factor index chuncks
    size_t next_JJ = 0;
    #pragma omp parallel
    {

        // try to stop BLAS from using too many threads
        sgchol::blas::limit_threads(1);

        // prepare work vectors
        std::vector<double> work(nn, 0.0);

        // loop over cholesky factor index chunks, dividing among threads
        while (true) {

            // Check if we are done.  If so, break.  Otherwise, get the next cholesky chunk index.
            bool to_break = false;
            size_t JJ;
            #pragma omp critical
            {
                if (next_JJ >= m_JJend) {
                    to_break = true;
                } else {
                    JJ = next_JJ++;
                }
            }
            if (to_break) {
                break;
            }

            // loop over MOs
            for (size_t j = 0; j < m_nmo; j++) {

                // loop over right-index tile groups
                for (size_t qg : m_xx_in_JJj.at(JJ).at(j)) {

                    // get the position of the jth MO in the R^{J}_{qg,j} tile
                    const size_t rjpos = find_mo_pos_in_tile(j, JJ, qg);

                    // get the start and stop of the right AO index (in the tile group ordered AO index space)
                    const size_t qstart = m_aotg.TGO_beg(qg);
                    const size_t qstop  = m_aotg.TGO_end(qg);

                    // get the stride between the different MOs' parts of the right tile
                    const size_t rstride = m_tiles.at(JJ).at(qg).len(0) * m_tiles.at(JJ).at(qg).len(1);

                    // get the pointer to the right tile data we need
                    const double * rptr = m_tiles.at(JJ).at(qg).data() + rjpos * rstride;

                    // loop over left-index tile groups
                    for (size_t pg : m_xx_in_JJj.at(JJ).at(j)) {

                        // get the position of the jth MO in the R^{J}_{pg,j} tile
                        const size_t ljpos = find_mo_pos_in_tile(j, JJ, pg);

                        // get the start and stop of the left AO index (in the group-ordered AO index space)
                        const size_t pstart = m_aotg.TGO_beg(pg);
                        const size_t pstop  = m_aotg.TGO_end(pg);

                        // get the stride between the different MOs' parts of the left tile
                        const size_t lstride = m_tiles.at(JJ).at(pg).len(0) * m_tiles.at(JJ).at(pg).len(1);

                        // get the pointer to the left tile data we need
                        const double * lptr = m_tiles.at(JJ).at(pg).data() + ljpos * lstride;

                        // get the pointer to the first position of the work array that this matmul adds to
                        double * wptr = work.data() + pstart + qstart * n;

                        // perform the matmul
                        const size_t outrows = pstop - pstart;
                        const size_t outcols = qstop - qstart;
                        const size_t  inrows = m_Jchunksize;
                        sgchol::blas::dgemm('T', 'N', outrows, outcols, inrows,
                                            1.0, lptr, m_Jchunksize,
                                                 rptr, inrows,
                                            1.0, wptr, n );

                    } // end loop over pg

                } // end loop over qg

            } // end loop over j

        } // end parallel loop over JJ

        // NOTE: the addition to the K matrix here should be handled with an omp reduction.
        // NOTE: OR we could use locks within the qg loop.  That may be even better.

        // add this thread's contribution to the K matrix
        #pragma omp critical
        {

            // note we convert the AO ordering from TGO to OO here
            for (size_t qg = 0; qg < m_aotg.ntg(); qg++) {
                const size_t qstart = m_aotg.TGO_beg(qg);
                const size_t qstop  = m_aotg.TGO_end(qg);
                for (size_t pg = 0; pg < m_aotg.ntg(); pg++) {
                    const size_t pstart = m_aotg.TGO_beg(pg);
                    const size_t pstop  = m_aotg.TGO_end(pg);
                    for (size_t q = qstart; q < qstop; q++) {
                        const size_t qq = m_aotg.OO_tgip2ao(qg,q-qstart);
                        for (size_t p = pstart; p < pstop; p++) {
                            const size_t pp = m_aotg.OO_tgip2ao(pg,p-pstart);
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

/**
 * @brief Evaluates the coulomb matrix J from the tiled R^{J}_{x,j} tensor.
 *
 *    Jmat_{p,q} = sum_{J,x,j} L^{J}_{p,q} R^{J}_{x,j} C_{x,j}
 *
 * @param n The number of AOs.
 * @param LJxy The TiledCholFacJJxxyy object, which holds tiles of the sparse L^{J}_{x,y}.
 * @param mocoeffTGO The MO coefficients in column-major order using the AO tile group ordering (TGO).
 * @param Jmat Pointer to an array of length n * n where the coulomb matrix is to be stored.
 */
void TiledCholFacJJxxjj::evaluate_coulomb_matrix_J(const size_t n, const TiledCholFacJJxxyy & LJxy, const std::vector<double> & mocoeffTGO, double * Jmat) const {

    // make sure the number of AOs matches
    if ( n != m_aotg.nao() || n != LJxy.nao() ) {
        std::cerr << "Problem in TiledCholFacJJxxjj::evaluate_coulomb_matrix_J: mismatch between n and the number of AOs." << std::endl;
        throw std::runtime_error("Problem in TiledCholFacJJxxjj::evaluate_coulomb_matrix_J: mismatch between n and the number of AOs.");
    }

    // make sure the number of MO coefficients makes sense
    if ( mocoeffTGO.size() % m_aotg.nao() != 0 ) {
        std::cerr << "Problem in TiledCholFacJJxxjj::evaluate_coulomb_matrix_J: mocoeffTGO size should be a multiple of the # of AOs." << std::endl;
        throw std::runtime_error("Problem in TiledCholFacJJxxjj::evaluate_coulomb_matrix_J: mocoeffTGO size should be a multiple of the # of AOs.");
    }

    // make sure the number of MOs is what we expect
    if ( mocoeffTGO.size() / m_aotg.nao() != m_nmo ) {
        std::cerr << "Problem in TiledCholFacJJxxjj::evaluate_coulomb_matrix_J: mocoeffTGO had unexpected number of MOs." << std::endl;
        throw std::runtime_error("Problem in TiledCholFacJJxxjj::evaluate_coulomb_matrix_J: mocoeffTGO had unexpected number of MOs.");
    }

    // fill the J matrix with zeros
    const size_t nn = n * n;
    #pragma omp parallel for
    for (size_t i = 0; i < nn; i++) {
        Jmat[i] = 0.0;
    }

    // perform a threaded loop over the cholesky factor index chuncks
    size_t next_JJ = 0;
    #pragma omp parallel
    {

        // try to stop BLAS from using too many threads
        sgchol::blas::limit_threads(1);

        // prepare work vectors
        std::vector<double> work(m_aotg.max_AO_tile_len() * std::max(m_nmo, m_aotg.max_AO_tile_len()), 0.0);
        std::vector<double> RCvec(m_Jchunksize, 0.0);
        std::vector<double> threadJmat(nn, 0.0);

        // loop over cholesky factor index chunks, dividing among threads
        while (true) {

            // Check if we are done.  If so, break.  Otherwise, get the next cholesky chunk index.
            bool to_break = false;
            size_t JJ;
            #pragma omp critical
            {
                if (next_JJ >= m_JJend) {
                    to_break = true;
                } else {
                    JJ = next_JJ++;
                }
            }
            if (to_break) {
                break;
            }

            // initialize the RC vector
            std::fill(RCvec.begin(), RCvec.end(), 0.0);

            // loop over xx tile groups to build the RC vector
            for (size_t xx = 0; xx < m_aotg.ntg(); xx++) {

                // get the R^{J}_{x,j} tile for this JJ and xx
                const SparseTile3DCCN & Rtile = m_tiles.at(JJ).at(xx);

                // Nothing to do if there are no MOs in this tile.
                // Also, this continue saves us from some BLAS libraries tossing errors if ldb is zero.
                if ( Rtile.len(2) == 0 ) continue;

                // get the positions that tell us where to copy from
                const size_t xb = m_aotg.TGO_beg(xx);
                const size_t xe = m_aotg.TGO_end(xx);
                if ( (xe - xb) * Rtile.len(2) > work.size() ) {
                    std::cerr << "Problem in TiledCholFacJJxxjj::evaluate_coulomb_matrix_J: work array is too small." << std::endl;
                    throw std::runtime_error("Problem in TiledCholFacJJxxjj::evaluate_coulomb_matrix_J: work array is too small.");
                }

                // loop over MO indices to prepare the work array
                size_t mo_count = 0;
                for (size_t j : Rtile.right_indices()) {

                    // get the range to copy from
                    const double * ptr_b = mocoeffTGO.data() + xb + j * n;
                    const double * ptr_e = mocoeffTGO.data() + xe + j * n;

                    // get the location to copy to
                    double * ptr_out = work.data() + (mo_count++) * (xe - xb);

                    // copy the MO coefficients
                    std::copy(ptr_b, ptr_e, ptr_out);

                } // end loop over j

                // ensure MO count came out as expected
                if ( mo_count != Rtile.len(2) ) {
                    std::cerr << "Problem in TiledCholFacJJxxjj::evaluate_coulomb_matrix_J: MO count came out wrong." << std::endl;
                    throw std::runtime_error("Problem in TiledCholFacJJxxjj::evaluate_coulomb_matrix_J: MO count came out wrong.");
                }

                // perform the matmul
                const size_t outrows = m_Jchunksize;
                const size_t outcols = 1;
                const size_t  inrows = (xe - xb) * Rtile.len(2);
                sgchol::blas::dgemm('N', 'N', outrows, outcols, inrows,
                                    1.0, Rtile.data(), outrows,
                                          work.data(), inrows,
                                    1.0, RCvec.data(), outrows);

            } // end loop over xx for building the RC vector

            // loop over the xx tile group index to contract RC vector with LJxy tiles
            for (size_t xx = 0; xx < m_aotg.ntg(); xx++) {

                // get the positions that tell us where this tile group begins and ends
                const size_t xb = m_aotg.TGO_beg(xx);
                const size_t xe = m_aotg.TGO_end(xx);

                // get the yytiles vector reference
                const std::vector<SparseTile3DCCC> & yytiles = LJxy.yytile_view(JJ, xx);

                // loop over the yy tiles
                for (const SparseTile3DCCC & yyt : yytiles) {

                    // get the positions that tell us where this tile's y range begins and ends
                    const size_t yb = yyt.beg(2);
                    const size_t ye = yyt.end(2);
                    
                    // ensure the work array is large enough
                    if ( yyt.len(1) * yyt.len(2) > work.size() ) {
                        std::cerr << "Problem in TiledCholFacJJxxjj::evaluate_coulomb_matrix_J: work array is too small." << std::endl;
                        throw std::runtime_error("Problem in TiledCholFacJJxxjj::evaluate_coulomb_matrix_J: work array is too small.");
                    }

                    // ensure the ranges match the sizes
                    if ( (xe-xb) != yyt.len(1) || (ye-yb) != yyt.len(2) ) {
                        std::cerr << "Problem in TiledCholFacJJxxjj::evaluate_coulomb_matrix_J: xb/xe/yb/ye ranges do not match sizes." << std::endl;
                        throw std::runtime_error("Problem in TiledCholFacJJxxjj::evaluate_coulomb_matrix_J: xb/xe/yb/ye ranges do not match sizes.");
                    }

                    // perform the matmul
                    const size_t outrows = 1;
                    const size_t outcols = yyt.len(1) * yyt.len(2);
                    const size_t  inrows = m_Jchunksize;
                    sgchol::blas::dgemm('N', 'N', outrows, outcols, inrows,
                                        1.0, RCvec.data(), outrows,
                                               yyt.data(), inrows,
                                        0.0,  work.data(), outrows);

                    // add the result to the J matrix
                    for (size_t y = yb; y < ye; y++) {
                        sgchol::blas::daxpy(xe-xb, 1.0, work.data() + (y-yb)*(xe-xb), 1, threadJmat.data() + xb + y * n, 1);
                    }

                } // end loop over yy tiles

            } // end loop over the xx tile group index for contracting RC vector with LJxy tiles

        } // end parallel loop over JJ

        // NOTE: the addition to the J matrix here should be handled with an omp reduction.
        // NOTE: OR we could use locks within the qg loop.  That may be even better.

        // add this thread's contribution to the J matrix
        #pragma omp critical
        {

            // note we convert the AO ordering from TGO to OO here
            for (size_t qg = 0; qg < m_aotg.ntg(); qg++) {
                const size_t qstart = m_aotg.TGO_beg(qg);
                const size_t qstop  = m_aotg.TGO_end(qg);
                for (size_t pg = 0; pg < m_aotg.ntg(); pg++) {
                    const size_t pstart = m_aotg.TGO_beg(pg);
                    const size_t pstop  = m_aotg.TGO_end(pg);
                    for (size_t q = qstart; q < qstop; q++) {
                        const size_t qq = m_aotg.OO_tgip2ao(qg,q-qstart);
                        for (size_t p = pstart; p < pstop; p++) {
                            const size_t pp = m_aotg.OO_tgip2ao(pg,p-pstart);
                            Jmat[pp + qq * n] += threadJmat.at(p + q * n);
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
