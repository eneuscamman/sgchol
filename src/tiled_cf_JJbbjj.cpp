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
 * @brief Constructs a TiledCholFacJJbbjj object.
 *
 * @param LJxy The TiledCholFacJJxxyy object, which holds the tiles of the sparse L^{J}_{x,y} matrix.
 * @param mocoeff On entry, the MO coefficients in column-major order with the original ordering (OO) of AOs.
 *                Each column is an MO.  The rows range over the AOs.
 *                On exit, the MO coefficients are reordered to match the tile group ordering (TGO).
 */
TiledCholFacJJbbjj::TiledCholFacJJbbjj(const TiledCholFacJJxxjj & LJxj, const std::vector<double> & mocoeff_in)
: TiledCholFacJJBase(LJxj), m_jnmo(LJxj.nmo())
{

    //std::cout << "STATUS CHECK: entering TiledCholFacJJbbjj constructor" << std::endl;

    // get the number of AOs
    const size_t n = m_aotg.nao();

    // make sure the number of MO coefficients makes sense
    if ( mocoeff_in.size() % n != 0 ) {
        std::cerr << "Problem in TiledCholFacJJbbjj constructor: size of mocoeff should be a multiple of the # of AOs." << std::endl;
        throw std::runtime_error("Problem in TiledCholFacJJbbjj constructor: size of mocoeff should be a multiple of the # of AOs.");
    }

    // set the number of b MOs
    m_bnmo = mocoeff_in.size() / n;
    if ( m_bnmo == 0 ) {
        std::cerr << "Problem in TiledCholFacJJbbjj constructor: number of b MOs is zero." << std::endl;
        throw std::runtime_error("Problem in TiledCholFacJJbbjj constructor: number of b MOs is zero.");
    }

    // reorder the MO coefficients to match the AO ordering set by the tile groups
    std::vector<double> mocoeff;
    m_aotg.mocoeff_OO_to_TGO(mocoeff_in, mocoeff);

    // create an array of MO coefficient tiles
    std::vector<SparseTile2DCC> mo_coeff_tiles(m_aotg.ntg() * m_bnmo);
    #pragma omp parallel for
    for (size_t b = 0; b < m_bnmo; b++) {
        const size_t bb = b;
        const size_t be = b+1;
        for (size_t xx = 0; xx < m_aotg.ntg(); xx++) {
            const size_t xb = m_aotg.TGO_beg(xx);
            const size_t xe = m_aotg.TGO_end(xx);
            mo_coeff_tiles.at(xx + b * m_aotg.ntg()) = SparseTile2DCC(xb, xe, bb, be, mocoeff.data() + xb + bb * n);
        }
    }

    // prepare vectors to hold the resulting tiles
    m_tiles.resize(m_jnmo);
    for (size_t j = 0; j < m_jnmo; j++) {
        m_tiles.at(j).resize(m_JJend);
    }

    //std::cout << "STATUS CHECK: about to start JJ loop in TiledCholFacJJbbjj constructor" << std::endl;

    // perform a threaded loop over the cholesky factors
    size_t next_JJ = 0;
    #pragma omp parallel
    {

        // get thread id
        const int tid = omp_get_thread_num();

        // try to stop BLAS from using too many threads
        sgchol::blas::limit_threads(1);

        // prepare work vectors
        std::vector<double> workvec(m_aotg.max_AO_tile_len() * m_bnmo, 0.0);
        std::vector<std::pair<double,size_t> > s2end_vec;
        std::vector<size_t> keep_cols(m_bnmo);
        std::vector<size_t> keep_bvls(m_bnmo);
        std::vector<size_t> bvalvec(m_bnmo);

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

            // loop over the j MOs
            for (size_t j = 0; j < m_jnmo; j++) {

                // get a reference to the vector telling which xx tiles have above-threshold elements for this JJ and j
                const std::vector<size_t> & above_thresh_xx = LJxj.xx_for_JJ_and_j(JJ, j);

                // loop over b MOs to find out which ones could give above-threshold contributions
                size_t nbval = 0;
                for (size_t b = 0; b < m_bnmo; b++) {

                    // initialize the norm bound for the (JJ,b,j) slice
                    double tot = 0.0;

                    // loop over the xx chunks that are above threshold for this JJ and j
                    for ( size_t xx : above_thresh_xx ) {

                        // get a reference to the (JJ,xx) tile of LJxj
                        const SparseTile3DCCN & xxtile = LJxj.tile_view(JJ, xx);

                        // add the upper bound from this contribution to the total
                        tot += xxtile.norm1(0) * mo_coeff_tiles.at( xx + b * m_aotg.ntg()).norm1(0);

                    } // end loop over xx

                    // If it could be above-threshold, include this MO in the output tile
                    if ( tot >= m_tol ) {
                        bvalvec.at(nbval++) = b;
                    }

                } // end loop over b

                // nothing to do if there are no above-threshold b MOs
                if ( nbval == 0 ) continue;

                // Determine which of the matmuls if any can be skipped while keeping the error below threshold.
                // The last nsmall elements of s2end_vec will mark the ones that we can skip.
                // The other elements of s2end_vec will mark the ones we need to do.
                const size_t nsmall = sgchol::smallest_to_end_with_sum_cap(above_thresh_xx, s2end_vec, m_tol,
                        [&](const size_t xx) {
                            double norm1xb = 0.0;
                            for (auto bit = bvalvec.begin(); bit != bvalvec.begin() + nbval; bit++)
                                norm1xb = std::max(norm1xb, mo_coeff_tiles.at( xx + (*bit) * m_aotg.ntg()).norm1(0));
                            return norm1xb * LJxj.tile_view(JJ, xx).norm1(0);
                        });

                // nothing to do if all contributions would be truncated
                if (nsmall == above_thresh_xx.size()) continue;

                // prepare the output tile
                SparseTile2DCN & out_tile = m_tiles.at(j).at(JJ);
                {
                    const size_t Jb = JJ * m_Jchunksize;
                    const size_t Je = Jb + m_Jchunksize;
                    out_tile = SparseTile2DCN(Jb, Je, nbval, bvalvec);
                }

                // One by one, prepare for and perform the matmuls that cannot be skipped.
                for (size_t qq = 0; qq < above_thresh_xx.size() - nsmall; qq++) {

                    // get the value of xx for this matmul
                    const size_t xx = above_thresh_xx.at(s2end_vec.at(qq).second);
                    //const size_t xx = above_thresh_xx.at(qq);

                    // get the tile from LJxj to use in this matmul
                    const SparseTile3DCCN & Jxj_tile = LJxj.tile_view(JJ, xx);

                    // get the position of j within this tile's MOs
                    const size_t jpos = Jxj_tile.right_ind_pos(j);

                    // make sure that j was found
                    if (jpos == Jxj_tile.right_indices().size()) {
                        #pragma omp critical
                        {
                            std::cerr << "Problem in TiledCholFacJJbbjj constructor: failed to find jpos for j = " << j << std::endl;
                            throw std::runtime_error("Problem in TiledCholFacJJbbjj constructor: failed to find jpos.");
                        }
                    }

                    // get the pointer to the data within this tile corresponding to MO j
                    const double * const Jxj_data = Jxj_tile.data() + jpos * Jxj_tile.len(0) * Jxj_tile.len(1);
                    if ( (jpos+1) * Jxj_tile.len(0) * Jxj_tile.len(1) > Jxj_tile.size() ) {
                        #pragma omp critical
                        {
                            std::cerr << "Problem in TiledCholFacJJbbjj constructor: jpos will cause read past the end of Jxj_tile's array end" << std::endl;
                            throw std::runtime_error("Problem in TiledCholFacJJbbjj constructor: jpos will cause read past the end of Jxj_tile's array end");
                        }
                    }
                    
                    // Get the number of rows and columns for the right-hand matrix in the matmul
                    // and ensure the work array is big enough to hold it.
                    const size_t wrows = Jxj_tile.len(1);
                    const size_t wcols = nbval;
                    if ( workvec.size() < wrows * wcols) {
                        #pragma omp critical
                        {
                            std::cerr << "Problem in TiledCholFacJJbbjj constructor: work array is too small." << std::endl;
                            throw std::runtime_error("Problem in TiledCholFacJJbbjj constructor: work array is too small.");
                        }
                    }
                    
                    // fill the right-hand matrix
                    for (size_t q = 0; q < wcols; q++) {
                        const SparseTile2DCC & tref = mo_coeff_tiles.at( xx + bvalvec.at(q) * m_aotg.ntg() );
                        if ( tref.len(0) != wrows ) {
                            #pragma omp critical
                            {
                                std::cerr << "Problem in TiledCholFacJJbbjj constructor: MO tile rows differs from right matrix rows." << std::endl;
                                throw std::runtime_error("Problem in TiledCholFacJJbbjj constructor: MO tile rows differs from right matrix rows.");
                            }
                        }
                        std::copy(tref.data(), tref.data() + wrows, workvec.begin() + q * wrows);
                    }

                    // double check dimensions
                    const size_t noutrows = Jxj_tile.len(0);
                    if (    out_tile.len(0) != noutrows || out_tile.len(1) != nbval
                         || noutrows != m_Jchunksize || out_tile.size() != noutrows * wcols ) {
                        #pragma omp critical
                        {
                            std::cerr << "Problem in TiledCholFacJJbbjj constructor: dimensional problem in matmul setup." << std::endl;
                            throw std::runtime_error("Problem in TiledCholFacJJbbjj constructor: dimensional problem in matmul setup.");
                        }
                    }
                    
                    // perform the matmul
                    //std::cout << "STATUS CHECK: about to call dgemm in qq loop in TiledCholFacJJbbjj constructor" << std::endl;
                    sgchol::blas::dgemm('N', 'N', noutrows, wcols, wrows,
                                        1.0,        Jxj_data, noutrows,
                                              workvec.data(), wrows,
                                        1.0, out_tile.data(), noutrows );
                    //std::cout << "STATUS CHECK: finished dgemm in qq loop in TiledCholFacJJbbjj constructor" << std::endl;

                } // end loop over matmuls that cannot be skipped

                // determine which b MOs' columns ended up above threshold
                if ( keep_cols.size() < nbval ) {
                    #pragma omp critical
                    {
                        std::cerr << "Problem in TiledCholFacJJbbjj constructor: keep_cols array is too small." << std::endl;
                        throw std::runtime_error("Problem in TiledCholFacJJbbjj constructor: keep_cols array is too small.");
                    }
                }
                if ( out_tile.len(1) != nbval ) {
                    #pragma omp critical
                    {
                        std::cerr << "Problem in TiledCholFacJJbbjj constructor: out_tile.len(1) is not what we expected." << std::endl;
                        throw std::runtime_error("Problem in TiledCholFacJJbbjj constructor: out_tile.len(1) is not what we expected.");
                    }
                }
                size_t nkeepcols = 0;
                for (size_t q = 0; q < nbval; q++) {
                    if ( out_tile.norm1_of_dim0_fixing_dim1(q) >= m_tol ) {
                        keep_bvls.at(nkeepcols  ) = bvalvec.at(q);
                        keep_cols.at(nkeepcols++) = q;
                    }
                }

                // if there are any MOs we can trim out, do so
                if ( nkeepcols < nbval ) {
                    const size_t noutr = out_tile.len(0);
                    std::copy(keep_bvls.begin(), keep_bvls.begin() + nkeepcols, bvalvec.begin());
                    SparseTile2DCN trimmed_tile(out_tile.beg(), out_tile.end(), nkeepcols, keep_bvls);
                    for (size_t q = 0; q < nkeepcols; q++) {
                        const size_t qold = keep_cols.at(q);
                        std::copy(out_tile.data() + qold * noutr, out_tile.data() + (qold+1) * noutr, trimmed_tile.data() + q * noutr);
                    }
                    out_tile = trimmed_tile;
                }

                // have the output tile evaluate its 1-norms
                out_tile.evaluate_1norms();

            } // end loop over j

        } // end parallel loop over JJ

        // remove the BLAS thread limit
        sgchol::blas::remove_thread_limit();

    } // end omp parallel

    //std::cout << "STATUS CHECK: finished with TiledCholFacJJbbjj constructor" << std::endl << std::endl;

}

/**
 * @brief Evaluates a slice of the MO two-electron integrals using this and another TiledCholFacJJbbjj object.
 *
 *   If we label the MO indices for this object as b and j, and those for other as c and k,
 *   then we will evaluate the (bj|ck) slice of the MO two-electron integrals.
 *
 * @param other The other TiledCholFacJJbbjj object to use.
 * @param tei_slice Data array where the evaluated two-electron integrals will be stored.
 */
void TiledCholFacJJbbjj::compute_mo_tei_slice(const TiledCholFacJJbbjj & other, double * tei_slice) const {

    // get the dimensions of (bj|ck)
    const size_t nb = this->nbmo();
    const size_t nj = this->njmo();
    const size_t nc = other.nbmo();
    const size_t nk = other.njmo();

    // get the number of elements in (bj|ck)
    const size_t n_output_elem = nb * nj * nc * nk;

    // initialize the output array
    #pragma omp parallel for
    for (size_t i = 0; i < n_output_elem; i++) {
        tei_slice[i] = 0.0;
    }

    // get locks so that threads can be sure to write safely to different parts of the output array
    std::vector<omp_lock_t> locks( nc * nk );
    for (size_t k = 0; k < nk; k++) {
        for (size_t c = 0; c < nc; c++) {
            omp_init_lock( &locks.at( c + k * nc ) );
        }
    }

    // perform a threaded loop over the cholesky factors
    size_t next_JJ = 0;
    #pragma omp parallel
    {

        // get thread id
        const int tid = omp_get_thread_num();

        // try to stop BLAS from using too many threads
        sgchol::blas::limit_threads(1);

        // prepare work vectors
        std::vector<double> workvec(nb * nc, 0.0);
        std::vector<std::pair<double,size_t> > s2end_vec;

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

            // loop over the j MOs
            for (size_t j = 0; j < nj; j++) {

                // get a reference to the Jbj tile
                const SparseTile2DCN & Jbj_tile = m_tiles.at(j).at(JJ);

                // nothing to do if the tile is empty
                if ( Jbj_tile.empty() ) {
                    continue;
                }

                // loop over the k MOs
                for (size_t k = 0; k < nk; k++) {

                    // get a reference to the Jck tile
                    const SparseTile2DCN & Jck_tile = other.m_tiles.at(k).at(JJ);

                    // nothing to do if the tile is empty
                    if ( Jck_tile.empty() ) {
                        continue;
                    }

                    if ( workvec.size() < Jbj_tile.len(1) * Jck_tile.len(1) ) {
                        std::cerr << "Problem in TiledCholFacJJbbjj::compute_mo_tei_slice: work array is too small." << std::endl;
                        throw std::runtime_error("Problem in TiledCholFacJJbbjj::compute_mo_tei_slice: work array is too small.");
                    }

                    // perform the matmul
                    sgchol::blas::dgemm('T', 'N', Jbj_tile.len(1), Jck_tile.len(1), Jbj_tile.len(0),
                                        1.0, Jbj_tile.data(), Jbj_tile.len(0),
                                             Jck_tile.data(), Jck_tile.len(0),
                                        0.0,  workvec.data(), Jbj_tile.len(1) );

                    // add the result to the output array
                    const size_t lenb = Jbj_tile.len(1);
                    size_t ic = 0;
                    for ( size_t c : Jck_tile.right_indices() ) {
                        double * const data_ptr_jck = tei_slice + nb*j + nb*nj*c + nb*nj*nc*k;
                        omp_set_lock( &locks.at( c + k * nc ) );
                        size_t ib = 0;
                        for ( size_t b : Jbj_tile.right_indices() ) {
                            data_ptr_jck[b] += workvec[ib + lenb * ic];
                            ib++;
                        }
                        omp_unset_lock( &locks.at( c + k * nc ) );
                        ic++;
                    }

                } // end loop over k

            } // end loop over j

        } // end parallel loop over JJ

        // remove the BLAS thread limit
        sgchol::blas::remove_thread_limit();

    } // end omp parallel

    // destroy locks
    for (size_t k = 0; k < nk; k++) {
        for (size_t c = 0; c < nc; c++) {
            omp_destroy_lock( &locks.at( c + k * nc ) );
        }
    }

}

/**
 * @brief Evaluates a slice of the MO two-electron integrals.
 *
 *   If we label the MO indices for this object as b and j, and those for other as x and k,
 *   and those for mocoeff_in as x and c,
 *   then we will evaluate the (bj|ck) slice of the MO two-electron integrals.
 *
 * @param other The TiledCholFacJJxxjj object to use for the ck side of the integrals.
 * @param mocoeff_in The MO coefficients to convert x to c, in column-major order with the original ordering (OO) of AOs.
 * @param tei_slice Data array where the evaluated two-electron integrals will be stored.
 */
void TiledCholFacJJbbjj::compute_mo_tei_slice(const TiledCholFacJJxxjj & other, const std::vector<double> & mocoeff_in, double * tei_slice) const {

    // get the number of AOs
    const size_t n = m_aotg.nao();

    // make sure the number of MO coefficients makes sense
    if ( mocoeff_in.size() % n != 0 ) {
        const int el = __LINE__ - 1;
        std::cerr << "Problem on line " << el << " of file " << __FILE__ << ": size of mocoeff_in should be a multiple of the # of AOs." << std::endl;
        throw std::runtime_error("size of mocoeff_in should be a multiple of the # of AOs.");
    }

    // set the number of c MOs
    const size_t nc = mocoeff_in.size() / n;
    if ( nc == 0 ) {
        const int el = __LINE__ - 1;
        std::cerr << "Problem on line " << el << " of file " << __FILE__ << ": number of MOs should not be zero." << std::endl;
        throw std::runtime_error("number of MOs should not be zero.");
    }

    // reorder the MO coefficients to match the AO ordering set by the tile groups
    std::vector<double> mocoeff;
    m_aotg.mocoeff_OO_to_TGO(mocoeff_in, mocoeff);

    // create an array of MO coefficient tiles
    std::vector<SparseTile2DCC> mo_coeff_tiles(m_aotg.ntg() * nc);
    #pragma omp parallel for
    for (size_t c = 0; c < nc; c++) {
        const size_t cb = c;
        const size_t ce = c+1;
        for (size_t xx = 0; xx < m_aotg.ntg(); xx++) {
            const size_t xb = m_aotg.TGO_beg(xx);
            const size_t xe = m_aotg.TGO_end(xx);
            mo_coeff_tiles.at(xx + c * m_aotg.ntg()) = SparseTile2DCC(xb, xe, cb, ce, mocoeff.data() + xb + cb * n);
        }
    }

    // get the remaining dimensions of (bj|ck)
    const size_t nb = this->nbmo();
    const size_t nj = this->njmo();
    const size_t nk = other.nmo();

    // get the number of elements in (bj|ck)
    const size_t n_output_elem = nb * nj * nc * nk;

    // initialize the output array
    #pragma omp parallel for
    for (size_t i = 0; i < n_output_elem; i++) {
        tei_slice[i] = 0.0;
    }

    // get the largest number of above threshold k values that we might encounter
    size_t max_nkat = 0;
    for (size_t xx = 0; xx < m_aotg.ntg(); xx++) {
        max_nkat = std::max(max_nkat, other.nmo_related_to_tile_group(xx));
    }

    // Prepare space to hold the Q intermediates
    // Q^{j,xx}_{x,k,b} = sum_{J} L^{J}_{x,k} L^{J}_{j,b} 
    std::vector<std::unique_ptr<std::vector<double> > > Qwork;
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthread = omp_get_num_threads();
        if (tid == 0)
            Qwork.resize(nthread);
        #pragma omp barrier
        Qwork.at(tid).reset( new std::vector<double>( 2 * m_aotg.max_AO_tile_len() * max_nkat * nb, 0.0 ) );
    }

    // Prepare space to hold the Z intermediate.
    // Z^{j}_{k,b,c} = sum_{x} Q^{j,xx}_{x,k,b} C_{x,c} 
    std::vector<double> Zwork(max_nkat * nb * nc, 0.0);

    // loop over the j MOs
    for (size_t j = 0; j < nj; j++) {

        // loop over the tile group index xx
        for (size_t xx = 0; xx < m_aotg.ntg(); xx++) {

            // get the length of this tile group
            const size_t tglen = m_aotg.TGO_end(xx) - m_aotg.TGO_beg(xx);

            // get the number of above threshold k for this tile group
            const size_t nkat = other.nmo_related_to_tile_group(xx);

            // get a pointer to the list of k values that are above threshold for this xx
            const size_t * const klist_for_this_xx = other.jlist_for_tile_group_beg(xx);

            // get a pointer that we will set to the Q intermediate once it has been evaluated
            const double * Qresult = nullptr;

            // nothing to do if there are no k values above threshold for this tile group
            if (nkat == 0) continue;

            // Perform a threaded loop over the cholesky factors
            size_t next_JJ = 0;
            #pragma omp parallel
            {

                // get thread id
                const int tid = omp_get_thread_num();

                // try to stop BLAS from using too many threads
                sgchol::blas::limit_threads(1);

                // Get the size of the Q intermediate, get a pointer to where to store it, and fill it with zeros.
                const size_t Qsize = tglen * nkat * nb;
                double * const Qptr = Qwork.at(tid)->data();
                std::fill(Qptr, Qptr + 2 * Qsize, 0.0);

                // prepare work vectors
                //std::vector<double> workvec(nb * nc, 0.0);
                //std::vector<std::pair<double,size_t> > s2end_vec;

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

                    // get references to the tiles that will be invovled in this gemm
                    const SparseTile3DCCN & Jxk_tile = other.tile_view(JJ, xx);
                    const SparseTile2DCN & jJb_tile = m_tiles.at(j).at(JJ);

                    // if either tile is empty, then there is no contribution to Q
                    if ( Jxk_tile.empty() || jJb_tile.empty() ) continue;

                    // prepare for the gemm
                    const size_t nb_for_this_tile = jJb_tile.len(1);
                    const size_t nxk = Jxk_tile.len(1) * Jxk_tile.len(2);
                    if ( Jxk_tile.len(1) != tglen ) {
                        std::cerr << "Problem in TiledCholFacJJbbjj::compute_mo_tei_slice: Jxk_tile.len(1) != tglen." << std::endl;
                        throw std::runtime_error("Problem in TiledCholFacJJbbjj::compute_mo_tei_slice: Jxk_tile.len(1) != tglen.");
                    }
                    if ( Jxk_tile.len(2) > nkat ) {
                        std::cerr << "Problem in TiledCholFacJJbbjj::compute_mo_tei_slice: Jxk_tile.len(2) > nkat." << std::endl;
                        throw std::runtime_error("Problem in TiledCholFacJJbbjj::compute_mo_tei_slice: Jxk_tile.len(2) > nkat.");
                    }
                    if ( nb_for_this_tile > nb ) {
                        std::cerr << "Problem in TiledCholFacJJbbjj::compute_mo_tei_slice: nb_for_this_tile > nb." << std::endl;
                        throw std::runtime_error("Problem in TiledCholFacJJbbjj::compute_mo_tei_slice: nb_for_this_tile > nb.");
                    }
                    if ( nxk == 0 ) {
                        std::cerr << "Problem in TiledCholFacJJbbjj::compute_mo_tei_slice: nxk == 0." << std::endl;
                        throw std::runtime_error("Problem in TiledCholFacJJbbjj::compute_mo_tei_slice: nxk == 0.");
                    }
                    if ( jJb_tile.len(0) == 0 ) {
                        std::cerr << "Problem in TiledCholFacJJbbjj::compute_mo_tei_slice: jJb_tile.len(0) == 0." << std::endl;
                        throw std::runtime_error("Problem in TiledCholFacJJbbjj::compute_mo_tei_slice: jJb_tile.len(0) == 0.");
                    }

                    // perform the gemm and put its output at Qptr
                    sgchol::blas::dgemm('T', 'N', nxk, nb_for_this_tile, Jxk_tile.len(0),
                                        1.0, Jxk_tile.data(), Jxk_tile.len(0),
                                             jJb_tile.data(), jJb_tile.len(0),
                                        0.0,            Qptr, nxk );

                    // Add the Q intermediate contributions from this JJ to this thread's running total,
                    // being careful to account for the fact that each individual JJ tile only contributes
                    // to the elements of some of the above-threshold k values.
                    double * const Qsum = Qptr + Qsize;
                    const auto mo_pos_beg = other.mo_positions_for_tile_beg(JJ, xx);
                    const auto mo_pos_end = other.mo_positions_for_tile_end(JJ, xx);
                    for (size_t bb = 0; bb < nb_for_this_tile; bb++) {
                        const size_t b = jJb_tile.right_indices().at(bb);
                        size_t kcount = 0;
                        for (auto kpos_it = mo_pos_beg; kpos_it != mo_pos_end; kpos_it++) {
                            blas::daxpy(tglen, 1.0, Qptr + bb * nxk          +     kcount * tglen, 1,
                                                    Qsum +  b * nkat * tglen + (*kpos_it) * tglen, 1);
                            kcount++;
                        }
                        if ( kcount != Jxk_tile.len(2) ) {
                            std::cerr << "Problem in TiledCholFacJJbbjj::compute_mo_tei_slice: kcount != nkat." << std::endl;
                            throw std::runtime_error("Problem in TiledCholFacJJbbjj::compute_mo_tei_slice: kcount != nkat.");
                        }
                    }

                } // end parallel loop over JJ

                // Add up the Q contributions from all threads.
                auto adder = [=](std::unique_ptr<std::vector<double> > & aptr, std::unique_ptr<std::vector<double> > & bptr) {
                    blas::daxpy(Qsize, 1.0, bptr->data() + Qsize, 1, aptr->data() + Qsize, 1);
                };
                thread_reduce(Qwork, adder);

                // At this point, the Q intermediate is located at:  Qwork.at(0)->data() + Qsize.
                if (tid == 0) {
                    Qresult = Qwork.at(0)->data() + Qsize;
                }

                // remove the BLAS thread limit
                sgchol::blas::remove_thread_limit();

            } // end omp parallel

            if ( nb == 0 ) {
                std::cerr << "Problem in TiledCholFacJJbbjj::compute_mo_tei_slice: nb == 0." << std::endl;
                throw std::runtime_error("Problem in TiledCholFacJJbbjj::compute_mo_tei_slice: nb == 0.");
            }
            if ( nkat == 0 ) {
                std::cerr << "Problem in TiledCholFacJJbbjj::compute_mo_tei_slice: nkat == 0." << std::endl;
                throw std::runtime_error("Problem in TiledCholFacJJbbjj::compute_mo_tei_slice: nkat == 0.");
            }
            if ( n == 0 ) {
                std::cerr << "Problem in TiledCholFacJJbbjj::compute_mo_tei_slice: n == 0." << std::endl;
                throw std::runtime_error("Problem in TiledCholFacJJbbjj::compute_mo_tei_slice: n == 0.");
            }

            // perform the gemm to get the Z intermediate
            sgchol::blas::dgemm('T', 'N', nkat * nb, nc, tglen,
                                1.0,  Qresult, tglen,
                                      mocoeff.data() + m_aotg.TGO_beg(xx), n,
                                0.0,  Zwork.data(), nkat * nb );

            // add the result to the output array
            const size_t nkatnb = nkat * nb;
            const size_t nbnj = nb * nj;
            #pragma omp parallel
            {

                // try to stop BLAS from using too many threads
                sgchol::blas::limit_threads(1);

                for (size_t k = 0; k < nkat; k++) {
                    double * const tei_with_offset = tei_slice + nb * j + nb * nj * nc * klist_for_this_xx[k];
                    const double * const Z_with_offset = Zwork.data() + k;
                    #pragma omp for
                    for (size_t c = 0; c < nc; c++) {
                        //for (size_t b = 0; b < nb; b++) {
                        //    tei_slice[ b + nb*j + nb*nj*c + nb*nj*nc*klist_for_this_xx[k] ] += Zwork[k + nkat * (b + nb * c)];
                        //}
                        blas::daxpy(nb, 1.0, Z_with_offset + nkatnb * c, nkat, tei_with_offset + nbnj * c, 1);
                    }
                }

                // remove the BLAS thread limit
                sgchol::blas::remove_thread_limit();

            } // end omp parallel

        } // end loop over xx

    } // end loop over j

}

void TiledCholFacJJbbjj::print_elements() const {

    for (size_t JJ = 0; JJ < m_JJend; JJ++) {
        for (size_t j = 0; j < m_jnmo; j++) {
            const SparseTile2DCN & tile = m_tiles.at(j).at(JJ);
            if ( tile.empty() ) {
                continue;
            }
            for (size_t bi = 0; bi < tile.right_indices().size(); bi++) {
                const size_t b = tile.right_indices().at(bi);
                for (size_t J = tile.beg(); J < tile.end(); J++) {
                    std::cout << "J = " << J << ", b = " << b << ", j = " << j << ", LJbj = "
                              << std::setprecision(15) << std::scientific
                              << tile.data()[bi * tile.len(0) + J - tile.beg()] << std::endl;
                }
            }
        }
    }
    std::cout << std::fixed << std::setprecision(6) << std::endl;

}

///*
//* @brief Places the elements of the cholesky factors into a row-major dense array.
//*
//* The output array LJbj_out should have size m_ncf * m_bnmo * m_jnmo.
//*
//* @param LJbj_out Output array to hold the cholesky factors in row-major dense format.
//*/
//void TiledCholFacJJbbjj::to_row_major_dense_LJbj(double * LJbj_out) const {
//
//    throw std::runtime_error("TiledCholFacJJbbjj::to_row_major_dense_LJbj implementation may be incomplete.  Need to check it carefully before using.");
//
//    // start by filling the output array with zeros
//    const size_t n_elements = m_ncf * m_bnmo * m_jnmo;
//    std::fill(LJbj_out, LJbj_out + n_elements, 0.0);
//
//    // perform a threaded loop over the cholesky index
//    #pragma omp parallel
//    {
//
//        // get thread id and number of threads
//        const int tid = omp_get_thread_num();
//        const int nthread = omp_get_num_threads();
//
//        // divide the J index values among threads
//        auto my_J_start_stop = sgchol::thread_start_stop(m_ncf, tid, nthread);
//        const size_t myJbeg = my_J_start_stop.first;
//        const size_t myJend = my_J_start_stop.second;
//
//        // loop over this thread's J values
//        for (size_t J = myJbeg; J < myJend; J++) {
//
//            // determine which JJ chunk this J belongs to
//            const size_t JJ = J / m_Jchunksize;
//
//            // determine the position of J within this chunk
//            const size_t Jpos = J % m_Jchunksize;
//
//            // loop over the j MOs
//            for (size_t j = 0; j < m_jnmo; j++) {
//
//                // loop over the non-zero b MOs in this tile
//                const SparseTile2DCN & tile = m_tiles.at(j).at(JJ);
//
//                for (size_t b : tile.right_indices() ) {
//
//                    // get the position of b within this tile
//                    const size_t bpos = tile.right_ind_pos(b);
//                    if ( bpos == tile.right_indices().size() ) {
//                        #pragma omp critical
//                        {
//                            std::cerr << "Problem in TiledCholFacJJbbjj::to_row_major_dense_LJbj: failed to find bpos." << std::endl;
//                            throw std::runtime_error("Problem in TiledCholFacJJbbjj::to_row_major_dense_LJbj: failed to find bpos.");
//                        }
//                    }
//
//                    // get the value of LJbj
//                    const double LJbj_val = tile.data()[ bpos * tile.len(0) + Jpos ];
//
//                    // place it into the output array
//                    LJbj_out[ J * m_bnmo * m_jnmo + b * m_jnmo + j ] = LJbj_val;
//
//                } // end loop over non-zero b MOs
//
//
//
//            }
//
//        }
//
//    }
//
//}

} // end namespace sgchol
