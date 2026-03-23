#include <cstdlib>
#include <vector>
#include <string>
#include <memory>
#include <utility>
#include <iostream>
#include <iomanip>
#include <exception>
#include <algorithm>
#include <numeric>
#include <chrono>
#include <cmath>
#include <omp.h>

#include "../tile_grouper.hpp"
#include "../sparse_tile.hpp"
#include "../blas_interface.hpp"
#include "../eri_vault.hpp"

namespace sgchol {

    namespace local_jk_details {
        std::string last_xyz;
        std::string last_basis;
        std::shared_ptr<sgchol::AOTileGrouper> ao_tile_grouper_ptr;
    } // end of namespace local_jk_details

/**
 * @brief Constructs a tiled RHF-style density matrix from the provided LCAO coefficients.
 * 
 * @param aotg The AO tile grouper that defines the AO tile groups.
 * @param nmo The number of molecular orbitals (MOs).
 * @param C The nao by nmo LCAO coefficient matrix for the (assumed to be localized) molecular orbitals in column-major order.
 * @param mo_cutoff_thresh The threshold below which MO coefficients are considered to be zero.
 * @return A matrix of density matrix tiles in tile group ordering (TGO).
 */
std::vector<SparseTile2DCC> rhf_dm_tiles(const sgchol::AOTileGrouper & aotg, const size_t nmo, const double * const C, const double mo_cutoff_thresh) {

    // get the number of tile groups and the number of atomic orbitals
    const size_t ntg = aotg.ntg();
    const size_t nao = aotg.nao();

    // store the LCAO coefficients in tile group ordering (TGO)
    std::vector<double> C_TGO(nao * nmo, 0.0);
    aotg.mocoeff_OO_to_TGO(std::vector<double>(C, C + nao * nmo), C_TGO);

    // initialize a column major, (ntg by nmo) matrix that holds pairs of max abs elements in each tile group and the tile group index
    std::vector<std::pair<double,size_t> > big_tg_by_mo(ntg * nmo, std::make_pair<double,size_t>(0.0, ntg+1));
    for (size_t i = 0; i < nmo; i++) {
        // get each tile groups' maximum absolute element value in this MO
        for (size_t m = 0; m < ntg; m++) {
            double maxabs = 0.0;
            const size_t tg_beg = aotg.TGO_beg(m);
            const size_t tg_end = aotg.TGO_end(m);
            for (size_t j = tg_beg; j < tg_end; j++)
                maxabs = std::max(maxabs, std::abs(C_TGO.at(j + nao * i)));
            big_tg_by_mo.at(m + ntg * i) = std::make_pair(maxabs, m);
        }
        // sort the tile groups in descending order of maximum abs element in this MO
        std::sort(big_tg_by_mo.begin() + ntg * i, big_tg_by_mo.begin() + ntg * (i+1),
                  [](const std::pair<double,size_t> & a, const std::pair<double,size_t> & b) {
                      return a.first > b.first;
                  });
    }

    // set up a column major, (ntg by ntg) array to hold the density matrix tiles
    std::vector<SparseTile2DCC> dm_tiles(ntg*ntg);

    // set up vectors to track which MOs contribute to which density matrix tiles
    std::vector<std::vector<size_t> > dm_contributors(ntg * ntg);

    // for each MO, determine which density matrix tiles it makes non-zero contributions to and enable those tiles
    for (size_t i = 0; i < nmo; i++) {
        size_t n = 0;
        while (big_tg_by_mo.at(n + ntg * i).first > mo_cutoff_thresh) { // loop over density matrix tile columns
            const size_t nx = big_tg_by_mo.at(n + ntg * i).second; // tile column index
            const size_t n_beg = aotg.TGO_beg(nx);
            const size_t n_end = aotg.TGO_end(nx);
            size_t m = 0;
            while (big_tg_by_mo.at(m + ntg * i).first > mo_cutoff_thresh) { // loop over density matrix tile rows
                const size_t mx = big_tg_by_mo.at(m + ntg * i).second; // tile row index
                const size_t m_beg = aotg.TGO_beg(mx);
                const size_t m_end = aotg.TGO_end(mx);
                SparseTile2DCC & tile = dm_tiles.at(mx + ntg * nx);
                if (tile.empty()) tile = SparseTile2DCC(m_beg, m_end, n_beg, n_end);
                dm_contributors.at(mx + ntg * nx).push_back(i);
                if (++m >= ntg) break;
            }
            if (++n >= ntg) break;
        }
    }

    // Get the maximum number of MO contributors to a density matrix tile.  Also, sort the contributors.
    const size_t max_mo_contributors = std::accumulate(dm_contributors.begin(), dm_contributors.end(), size_t(0),
                                                       [](size_t x, std::vector<size_t> & v) -> size_t {
                                                           std::sort(v.begin(), v.end());
                                                           return std::max(x, v.size());
                                                       });

    // get the maximum length of an AO tile
    const size_t max_tl = aotg.max_AO_tile_len();

    // allocate workspace for chunks of MO coefficients
    std::vector<double> L(max_tl * max_mo_contributors, 0.0);
    std::vector<double> R(max_tl * max_mo_contributors, 0.0);

    // loop over tiles and fill in the ones that are not trivial
    for (size_t m = 0; m < ntg; m++) {
        const size_t m_beg = aotg.TGO_beg(m);
        const size_t m_end = aotg.TGO_end(m);
        const size_t m_len = m_end - m_beg;
        for (size_t n = 0; n < ntg; n++) {
            const size_t n_beg = aotg.TGO_beg(n);
            const size_t n_end = aotg.TGO_end(n);
            const size_t n_len = n_end - n_beg;
            SparseTile2DCC & tile = dm_tiles.at(m + ntg * n);
            if ( tile.empty() ) continue; // nothing to do for a trivial tile
            std::vector<size_t> & mo_inds = dm_contributors.at(m + ntg * n);
            // fill the L and R arrays of MO coefficients
            for (size_t i = 0; i < mo_inds.size(); i++) {
                const double * data_beg = C_TGO.data() + m_beg + nao * mo_inds[i];
                const double * data_end = data_beg + m_len;
                std::copy(data_beg, data_end, L.data() + i * m_len);
                data_beg = C_TGO.data() + n_beg + nao * mo_inds[i];
                data_end = data_beg + n_len;
                std::copy(data_beg, data_end, R.data() + i * n_len);
            }
            // check that dimensions match
            if( m_len != tile.len(0) || n_len != tile.len(1) ) {
                std::cerr << "error in local_rhf_jk_build: tile size did not match dgemm when filling density matrix tiles" << std::endl;
                throw std::runtime_error("error in local_rhf_jk_build: tile size did not match dgemm when filling density matrix tiles");
            }
            // form the tile as L @ R.T
            sgchol::blas::dgemm('N', 'T', m_len, n_len, mo_inds.size(), 1.0, L.data(), m_len, R.data(), n_len, 0.0, tile.data(), m_len);
            // update the tile's 1-norms
            tile.evaluate_1norms();
        }
    }

    // return the density matrix tiles
    return dm_tiles;

}

/**
 * @brief Builds the RHF-style coulomb (J) and exchange (K) matrices for the provided local orbitals.
 * 
 * @param xyz The coordinates of the atoms in the system in Angstroms.
 * @param basis The name of the atomic orbital basis set (e.g. "cc-pvdz").
 * @param nao The number of atomic orbitals (AOs).
 * @param nmo The number of occupied molecular orbitals (MOs).
 * @param tol Error tolerance for the elements of J and K.
 * @param C The nao by nmo LCAO coefficient matrix for the (assumed to be localized) molecular orbitals in column-major order.
 * @param J On input, an nao by nao array.  On exit, hods the computed J matrix, which is symmetric.
 * @param K On input, an nao by nao array.  On exit, hods the computed K matrix, which is symmetric.
 * @param verbose Whether to print verbose output.
 */
void local_rhf_jk_build(const std::string & xyz, const std::string & basis, const size_t nao, const size_t nmo, const double tol,
                        const double * const C, double * const J, double * const K, const bool verbose) {

    // use a high-resolution timer to get the start time for this routine
    const auto t_start_overall = std::chrono::high_resolution_clock::now();

    // initialize some timing variables
    double t_eri_lookup_avg = 0.0;

    // whether to be careful with indexation when getting ERI tiles
    const bool careful_eri_lookup = true;

    //// get the number of threads
    //int n_total_threads = 1;
    //#pragma omp parallel
    //{
    //    const int tid = omp_get_thread_num();
    //    const int nthreads = omp_get_max_threads();
    //    if (tid == 0) n_total_threads = nthreads;
    //}

    if (verbose) std::cout << std::endl;

    // check whether the geometry and basis have changed since the last call
    std::string basis_lower(basis);
    std::transform(basis_lower.begin(), basis_lower.end(), basis_lower.begin(), [](char c) { return std::tolower(c); });
    const bool xyz_or_basis_changed = ( 
        local_jk_details::last_xyz != xyz ||
        local_jk_details::last_basis != basis_lower
    );
    if ( xyz_or_basis_changed ) {
        local_jk_details::last_xyz = xyz;
        local_jk_details::last_basis = basis_lower;
        std::cout << std::endl;
        std::cout << "#########################################################################################" << std::endl;
        std::cout << "### local_jk_build: geometry or basis changed.  Will perform re-initialization steps. ###" << std::endl;
        std::cout << "#########################################################################################" << std::endl;
    }

    // get access to the ERI vault, re-initializing it if necessary
    sgchol::ERIVault & eri_vault = sgchol::ERIVault::get_vault(xyz, basis_lower);

    // get a reference to the AO tile grouper
    const sgchol::AOTileGrouper & aotg = eri_vault.aotg();

    // check the number of AOs
    if ( nao != aotg.nao() ) {
        std::cerr << "local_jk_build: supplied number of AOs does not match what the tile grouper found" << std::endl;
        throw std::runtime_error("local_jk_build: number of AOs mismatch");
    }

    // get the number of tile groups (TG)
    const size_t ntg = aotg.ntg();

    // prepare the density matrix tiles
    const std::vector<SparseTile2DCC> dm_tiles = sgchol::rhf_dm_tiles(aotg, nmo, C, 1.0e-10);

    // Get a sorted vector of the density matrix tiles in descending order of their vectorized 1-norms.
    // Note that we simply omit tiles whose vectorized 1-norms are zero.
    // We also figure out the largest number of elements in a density matrix tile,
    // and we populate a column-major matrix of the tiles' vectorized 1-norms.
    std::vector<std::pair< std::pair<double,const SparseTile2DCC *>, std::pair<size_t,size_t> > > sorted_dm_tiles;
    size_t max_tile_nelems = 0;
    std::vector<double> dm_tile_vnrm1s(ntg * ntg, 0.0);
    for ( size_t tile_pq = 0; tile_pq < ntg * ntg; tile_pq++ ) {
        const SparseTile2DCC & t = dm_tiles.at(tile_pq);
        const size_t p = tile_pq % ntg; // tile row index
        const size_t q = tile_pq / ntg; // tile column index
        const size_t p_len = aotg.TGO_end(p) - aotg.TGO_beg(p);
        const size_t q_len = aotg.TGO_end(q) - aotg.TGO_beg(q);
        max_tile_nelems = std::max(max_tile_nelems, p_len * q_len);
        double vnrm1 = 0.0;
        for ( size_t j = 0; j < t.size(); j++ )
            vnrm1 += std::abs(t.data()[j]);
        if ( vnrm1 > 0.0 ) {
            sorted_dm_tiles.push_back( std::make_pair(std::make_pair(vnrm1, &t), std::make_pair(p,q)) );
            dm_tile_vnrm1s.at(p + ntg * q) = vnrm1;
        }
        // else {
        //    std::cerr << "local_rhf_jk_build: found a density matrix tile with a vectorized 1-norm of zero" << std::endl;
        //    std::cerr << "Tile indices = (" << p << "," << q << ")" << std::endl;
        //    throw std::runtime_error("local_rhf_jk_build: found a density matrix tile with a vectorized 1-norm of zero");
        //}
    }
    std::sort(sorted_dm_tiles.begin(), sorted_dm_tiles.end(),
          std::greater<std::pair< std::pair<double,const SparseTile2DCC *>, std::pair<size_t,size_t> > >());

    // print the sorted density matrix tile info
    if (verbose) {
        std::cout << "\nInfo for sorted density matrix tiles (P, Q, vectorized 1-norm):" << std::endl;
        for (const auto & x : sorted_dm_tiles)
            std::cout << std::setw(4) << x.second.first << std::setw(4) << x.second.second
                      << std::setw(24) << std::setprecision(12) << std::scientific << x.first.first << std::endl;
    }

    // evaluate the diagonal ERI tiles (PQ|PQ) (if they have not already been evaluated)
    auto t_eri_diag_start = std::chrono::high_resolution_clock::now();
    eri_vault.evaluate_diag_eri_tiles(careful_eri_lookup);
    auto t_eri_diag_end = std::chrono::high_resolution_clock::now();
    t_eri_lookup_avg += std::chrono::duration<double>(t_eri_diag_end - t_eri_diag_start).count();

    //std::cout << "\nFinished evaluating diagonal ERI tiles (PQ|PQ)." << std::endl;

    // extract the (pq|pq) diagonal sqrt ERI values and find the maximum sqrt diagonal value in each (PQ|PQ) tile
    std::vector<double> diag_eri_sqrts(nao * nao, 0.0);
    std::vector<double> d_eri_max_sqrt_tile_by_tile(ntg * ntg, 0.0);
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        const auto [start, stop] = sgchol::thread_start_stop(ntg * ntg, tid, nthreads);
        for ( size_t idx = start; idx < stop; idx++ ) {
            const size_t p = idx % ntg; // index of 1st tile group
            const size_t q = idx / ntg; // index of 2nd tile group
            auto tile_view = eri_vault.get_tile(p, q, p, q, nullptr, careful_eri_lookup);
            const SparseTileERI & tile = *tile_view.p;
            const size_t ibeg = tile.beg(0);
            const size_t iend = tile.end(0);
            const size_t jbeg = tile.beg(1);
            const size_t jend = tile.end(1);
            double max_in_tile = 0.0;
            if ( tile_view.k.swap_pq ) {
                for ( size_t j = jbeg; j < jend; j++ ) { // index of 2nd AO
                for ( size_t i = ibeg; i < iend; i++ ) { // index of 1st AO
                    //diag_eri_sqrts.at(i + nao * j) = std::sqrt( tile.at(j - jbeg, i - ibeg, j - jbeg, i - ibeg) );
                    diag_eri_sqrts.at(j + nao * i) = std::sqrt( tile.at(i - ibeg, j - jbeg, i - ibeg, j - jbeg) );
                    max_in_tile = std::max(max_in_tile, diag_eri_sqrts[j + nao * i]);
                } }
            } else {
                for ( size_t j = jbeg; j < jend; j++ ) { // index of 2nd AO
                for ( size_t i = ibeg; i < iend; i++ ) { // index of 1st AO
                    diag_eri_sqrts.at(i + nao * j) = std::sqrt( tile.at(i - ibeg, j - jbeg, i - ibeg, j - jbeg) );
                    max_in_tile = std::max(max_in_tile, diag_eri_sqrts[i + nao * j]);
                } }
            }
            d_eri_max_sqrt_tile_by_tile.at(p + ntg * q) = max_in_tile;
        }
    }

    // print the d_eri_max_sqrt_tile_by_tile matrix
    if (verbose) {
        std::cout << "\nd_eri_max_sqrt_tile_by_tile:" << std::endl;
        for (size_t p = 0; p < ntg; p++) {
            for (size_t q = 0; q < ntg; q++) {
                std::cout << " " << std::setw(24) << std::setprecision(12) << std::scientific
                        << d_eri_max_sqrt_tile_by_tile.at(p + ntg * q);
            }
            std::cout << std::endl;
        }
        std::cout << std::endl;
    }

    // print the diag_eri_sqrts matrix
    if (verbose) {
        std::cout << "diag_eri_sqrts:" << std::endl;
        for (size_t p = 0; p < nao; p++) {
            for (size_t q = 0; q < nao; q++) {
                std::cout << " " << std::setw(24) << std::setprecision(12) << std::scientific
                        << diag_eri_sqrts.at(p + nao * q);
            }
            std::cout << std::endl;
        }
        std::cout << std::endl;
    }

    // for each AO, find the maximum sqrt diagonal ERI value in each tile group
    std::vector<double> d_eri_max_sqrt_AO_by_tile(ntg * nao, 0.0);
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        const auto [start, stop] = sgchol::thread_start_stop(nao * ntg, tid, nthreads);
        for ( size_t idx = start; idx < stop; idx++ ) {
            const size_t ao_i   = idx % nao; // AO index
            const size_t tile_i = idx / nao; // tile group index
            const size_t tg_beg = aotg.TGO_beg(tile_i);
            const size_t tg_end = aotg.TGO_end(tile_i);
            double max_val = 0.0;
            for ( size_t j = tg_beg; j < tg_end; j++ )
                max_val = std::max(max_val, diag_eri_sqrts.at(j + nao * ao_i));
            d_eri_max_sqrt_AO_by_tile.at(ao_i + nao * tile_i) = max_val;
        }
    }

    // print the d_eri_max_sqrt_AO_by_tile matrix
    if (verbose) {
        std::cout << "d_eri_max_sqrt_AO_by_tile:" << std::endl;
        for (size_t p = 0; p < nao; p++) {
            for (size_t q = 0; q < ntg; q++) {
                std::cout << " " << std::setw(24) << std::setprecision(12) << std::scientific
                        << d_eri_max_sqrt_AO_by_tile.at(p + nao * q);
            }
            std::cout << std::endl;
        }
        std::cout << std::endl;
    }

    // ensure that the diag_eri_sqrts matrix is symmetric
    for ( size_t q = 0; q < nao; q++ ) {
    for ( size_t p = 0; p < q; p++ ) {
        if ( std::abs( diag_eri_sqrts.at(p + nao * q) - diag_eri_sqrts.at(q + nao * p) ) > 1.0e-13 ) {
            std::cerr << "error in local_rhf_jk_build: diag_eri_sqrts is not symmetric" << std::endl;
            std::cerr << "p = " << p << std::endl;
            std::cerr << "q = " << q << std::endl;
            std::cerr << "diag_eri_sqrts(p,q) = " << diag_eri_sqrts.at(p + nao * q) << std::endl;
            std::cerr << "diag_eri_sqrts(q,p) = " << diag_eri_sqrts.at(q + nao * p) << std::endl;
            std::cerr << "diff = " << ( diag_eri_sqrts.at(p + nao * q) - diag_eri_sqrts.at(q + nao * p) ) << std::endl;
            throw std::runtime_error("error in local_rhf_jk_build: diag_eri_sqrts is not symmetric");
        }
    } }

    // Get a sorted vector of the density matrix tiles in descending order of the quantity
    // sum_{rs in tile RS} sqrt( (rs|rs) ) * |dm_{rs}|
    std::vector<std::pair< std::pair<double,const SparseTile2DCC *>, std::pair<size_t,size_t> > > sorted_rsrs_dm_tiles(sorted_dm_tiles);
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        const auto [start, stop] = sgchol::thread_start_stop(sorted_rsrs_dm_tiles.size(), tid, nthreads);
        for ( size_t idx = start; idx < stop; idx++ ) {
            auto & obj = sorted_rsrs_dm_tiles.at(idx);
            const SparseTile2DCC & tile = *(obj.first.second); // density matrix tile
            double sum = 0.0;
            const size_t p_beg = tile.beg(0);
            const size_t p_end = tile.end(0);
            const size_t q_beg = tile.beg(1);
            const size_t q_end = tile.end(1);
            for (size_t q = q_beg; q < q_end; q++) { // loop over 2nd AO index in tile
            for (size_t p = p_beg; p < p_end; p++) { // loop over 1st AO index in tile
                const size_t cmpd = tile.cmpd_index(p - p_beg, q - q_beg);
                if (cmpd >= tile.size()) {
                    #pragma omp critical
                    {
                        std::cerr << "error in local_rhf_jk_build: cmpd index out of range in sorted_rsrs_dm_tiles build" << std::endl;
                        throw std::runtime_error("error in local_rhf_jk_build: cmpd index out of range in sorted_rsrs_dm_tiles build");
                    }
                }
                sum += diag_eri_sqrts.at(p + nao * q) * std::abs( tile.data()[cmpd] );
            } }
            obj.first.first = sum;
        }
    }
    std::sort(sorted_rsrs_dm_tiles.begin(), sorted_rsrs_dm_tiles.end(),
          std::greater<std::pair< std::pair<double,const SparseTile2DCC *>, std::pair<size_t,size_t> > >());

    // print sorted sorted_rsrs_dm_tiles values
    if (verbose) {
        std::cout << "printing sorted_rsrs_dm_tiles values" << std::endl;
        for (const auto & x : sorted_rsrs_dm_tiles)
            std::cout << std::setw(4) << x.second.first << " " << std::setw(4) << x.second.second
                      << " " << std::setw(24) << std::setprecision(12) << std::scientific << x.first.first << std::endl;
        std::cout << std::endl;
    }

    // get a vector of reverse cumulative sums of the above quantity
    std::vector<double> cumulative_rsrs_dm_sums(sorted_rsrs_dm_tiles.size());
    {
        double running_sum = 0.0;
        auto rsum_it = cumulative_rsrs_dm_sums.rbegin();
        for (auto it = sorted_rsrs_dm_tiles.crbegin(); it != sorted_rsrs_dm_tiles.crend(); rsum_it++, it++) {
            running_sum += it->first.first;
            *rsum_it = running_sum;
        }
    }

    // print sorted reverse cumulative sums of sorted_rsrs_dm_tiles values
    if (verbose) {
        std::cout << "printing cumulative_rsrs_dm_sums values" << std::endl;
        auto it = sorted_rsrs_dm_tiles.begin();
        for (const auto & x : cumulative_rsrs_dm_sums) {
            std::cout << std::setw(4) << it->second.first << " " << std::setw(4) << it->second.second
                      << " " << std::setw(24) << std::setprecision(12) << std::scientific << x << std::endl;
            it++;
        }
        std::cout << std::endl;
    }

    // If we want to screen contributions to J based on the errors that will be made in the RHF energy,
    // we can do so based on the cumulative_rsrs_dm_sums vector.
    // Let's say we want the J matrix contribution's per-electron error to be no more than tol.
    // The J energy sum can be bounded by 2 ( sum_pq |gamma_pq| B_pq )^2, where B_pq = sqrt( (pq|pq) ).
    // If we write this as 2 ( X + Y )^2, where X is the part of the sum we keep and Y is the part we drop,
    // then the error we make in the energy is bounded by 4 ( X + Y ) Y.
    // So, we choose Y based on ( tol * 2 * nmo ) / ( 4 * (X + Y) ) = 0.5 * ( tol * nmo ) / ( X + Y ).
    const double energy_based_J_thresh = 0.5 * tol * double(nmo) / std::max(cumulative_rsrs_dm_sums.front(), 1.0e-100);
    auto energy_based_J_end = std::upper_bound(cumulative_rsrs_dm_sums.begin(), cumulative_rsrs_dm_sums.end(), energy_based_J_thresh, std::greater<double>());
    const size_t energy_based_J_ntile = std::distance(cumulative_rsrs_dm_sums.begin(), energy_based_J_end);

    // print info about energy-based J screening
    if (verbose) {
        std::cout << "\nenergy-based J screening info:" << std::endl;
        std::cout << "energy_based_J_thresh = " << std::setw(24) << std::setprecision(12) << std::scientific << energy_based_J_thresh << std::endl;
        std::cout << "retained PQ tiles: " << std::endl;
        auto c_it = cumulative_rsrs_dm_sums.begin();
        for (auto it = sorted_rsrs_dm_tiles.begin(); c_it != energy_based_J_end; it++, c_it++)
            std::cout << std::setw(4) << it->second.first << " " << std::setw(4) << it->second.second << std::endl;
        std::cout << std::endl;
    }

    //const size_t nshell = eri_vault.nshell();
    //for (size_t s = 0; s < nshell; s++) {
    //    const size_t ao_beg = eri_vault.shells_first_ao_TGO(s);
    //    const size_t ao_end = eri_vault.shells_first_ao_TGO(s+1);
    //    std::cout << "shell " << std::setw(4) << s
    //              << "        ao_beg = " << std::setw(4) << ao_beg
    //              << "        ao_end = " << std::setw(4) << ao_end
    //              << "        n_ao = " << std::setw(4) << (ao_end - ao_beg)
    //              << std::endl;
    //}

    // get a vector holding info on the PQ shell pairs that survive the total energy screening.
    std::vector<std::pair<double, std::pair<size_t,size_t> > > energy_based_J_shellpairs;
    double total_energy_based_J_shellpairs_sum = 0.0;
    for (size_t idx = 0; idx < energy_based_J_ntile; idx++) {
        const size_t P = sorted_rsrs_dm_tiles.at(idx).second.first;  // tile row index
        const size_t Q = sorted_rsrs_dm_tiles.at(idx).second.second; // tile column index
        const SparseTile2DCC & dm_tile = *(sorted_rsrs_dm_tiles.at(idx).first.second);
        const size_t dm_tile_beg0 = dm_tile.beg(0);
        const size_t dm_tile_beg1 = dm_tile.beg(1);
        if (dm_tile_beg0 != aotg.TGO_beg(P) || dm_tile_beg1 != aotg.TGO_beg(Q)) {
            std::cerr << "error in local_rhf_jk_build: density matrix tile beginning indices did not match tile grouper in J shell pair screening" << std::endl;
            throw std::runtime_error("error in local_rhf_jk_build: density matrix tile beginning indices did not match tile grouper in J shell pair screening");
        }
        const size_t * p_shell_beg = eri_vault.tile_shells_beg_TGO(P);
        const size_t * p_shell_end = eri_vault.tile_shells_end_TGO(P);
        const size_t * q_shell_beg = eri_vault.tile_shells_beg_TGO(Q);
        const size_t * q_shell_end = eri_vault.tile_shells_end_TGO(Q);
        //std::cout << "\nP = " << P << std::endl;
        //std::cout << "Q = " << Q << std::endl;
        //std::cout << "dm_tile_beg0 = " << dm_tile_beg0 << std::endl;
        //std::cout << "dm_tile_beg1 = " << dm_tile_beg1 << std::endl;
        //std::cout << "dm_tile_end0 = " << dm_tile.end(0) << std::endl;
        //std::cout << "dm_tile_end1 = " << dm_tile.end(1) << std::endl;
        //std::cout << "p first shell = " << *p_shell_beg << std::endl;
        //std::cout << "p last  shell = " << *(p_shell_end-1) << std::endl;
        //std::cout << "p n     shell = " << eri_vault.tile_shell_count_TGO(P) << std::endl;
        //std::cout << "p shells:";
        //for (const size_t * pshell_it = p_shell_beg; pshell_it != p_shell_end; pshell_it++)
        //    std::cout << " " << *pshell_it;
        //std::cout << std::endl;
        //std::cout << "q first shell = " << *q_shell_beg << std::endl;
        //std::cout << "q last  shell = " << *(q_shell_end-1) << std::endl;
        //std::cout << "q n     shell = " << eri_vault.tile_shell_count_TGO(Q) << std::endl;
        //std::cout << "q shells:";
        //for (const size_t * qshell_it = q_shell_beg; qshell_it != q_shell_end; qshell_it++)
        //    std::cout << " " << *qshell_it;
        //std::cout << std::endl;
        for (const size_t * pshell_it = p_shell_beg; pshell_it != p_shell_end; pshell_it++) {
            const size_t p_beg = eri_vault.shells_first_ao_TGO(*pshell_it    );
            const size_t p_end = eri_vault.shells_first_ao_TGO(*pshell_it + 1);
            for (const size_t * qshell_it = q_shell_beg; qshell_it != q_shell_end; qshell_it++) {
                const size_t q_beg = eri_vault.shells_first_ao_TGO(*qshell_it    );
                const size_t q_end = eri_vault.shells_first_ao_TGO(*qshell_it + 1);
                //std::cout << "  pshell = " << *pshell_it << std::endl;
                //std::cout << "  qshell = " << *qshell_it << std::endl;
                //std::cout << "   p_beg = " << p_beg << std::endl;
                //std::cout << "   p_end = " << p_end << std::endl;
                //std::cout << "   q_beg = " << q_beg << std::endl;
                //std::cout << "   q_end = " << q_end << std::endl;
                double sum = 0.0;
                for (size_t p = p_beg; p < p_end; p++) {
                for (size_t q = q_beg; q < q_end; q++) {
                    if ( p < dm_tile_beg0 || q < dm_tile_beg1 ) {
                        std::cerr << "error in local_rhf_jk_build: AO index out of range in energy_based_J_shellpairs build" << std::endl;
                        throw std::runtime_error("error in local_rhf_jk_build: AO index out of range in energy_based_J_shellpairs build");
                    }
                    const size_t pq_cmp = dm_tile.cmpd_index(p - dm_tile_beg0, q - dm_tile_beg1);
                    sum += diag_eri_sqrts.at(p + nao * q) * std::abs( dm_tile.data()[pq_cmp] );
                } }
                energy_based_J_shellpairs.push_back( std::make_pair(sum, std::make_pair(*pshell_it, *qshell_it)) );
                total_energy_based_J_shellpairs_sum += sum;
            }
        }
    }
    const size_t J_sp_n_init = energy_based_J_shellpairs.size();

    // figure out which shell pairs to keep based on the energy-based J screening
    std::vector<std::pair<double,size_t> > J_sp_reordering;
    auto J_sp_m = [] (const std::pair<double,std::pair<size_t,size_t> > & x) { return x.first; }; // accessor for the bound value
    const double J_sp_cap = 0.5 * tol * double(nmo) / std::max(total_energy_based_J_shellpairs_sum, 1.0e-100);
    const size_t J_sp_ntk = J_sp_n_init - sgchol::smallest_to_end_with_sum_cap(energy_based_J_shellpairs, J_sp_reordering, J_sp_cap, J_sp_m);
    if (verbose) {
        std::cout << "Out of " << J_sp_n_init << " shell pairs, the J build must keep " << J_sp_ntk << " and can drop "
                  << (J_sp_n_init - J_sp_ntk) << " based on screening seeking to cap the per-electron error in the RHF energy." << std::endl;
    }

    // Note: in future, you may want to have separate lists of PQ tile index pairs for J and K.
    // This would allow you to pre-screen which tiles of J and K are going to be zero and
    // avoid adding them to the list of things for the threads to work on.

    // get a vector of upper-triangle PQ tile index pairs
    std::vector<std::pair<size_t,size_t> > PQ_tile_inds;
    for ( size_t q = 0; q < ntg; q++ )
    for ( size_t p = 0; p <= q; p++ )
        PQ_tile_inds.push_back( std::make_pair(p,q) );

    // get vector to hold thread workspaces
    std::vector< std::shared_ptr<std::vector<double> > > thread_workspaces;
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        if ( tid == 0 )
            thread_workspaces.resize(nthreads);
        #pragma omp barrier
        // Note: we can probably get away with less than 3 * max_tile_nelems here, but it will take careful logic.
        thread_workspaces.at(tid) = std::make_shared<std::vector<double> >(3 * max_tile_nelems, 0.0);
    }

    // Note: it may be that, during the first J build in an SCF procedure, more precise info about
    // some of the integral tiles and their contraction against DM tiles allows us to store useful
    // info that would let us truncate more aggressively in subsequent J builds.
    // Need to think about this more.

    // get the maximum size of a shell quartet block
    const size_t max_sqb_size = eri_vault.get_max_sqb_size();

    // Now the coulomb (J) build.  P, Q, R, S label tile indices in the pseudocode.
    //
    // We form J^{PQ}_{pq} = \sum_{RS} \sum_{rs in RS} (pq|rs) gamma^{RS}_{rs}
    //
    //   for each J^{PQ} tile:
    //     Use CS screening to determine which (RS) tiles can be safely neglected for this (PQ) tile.
    //     For each (RS) tile that is kept, look up or evaluate the (PQ|RS) integral tile.
    //     Perform the actual RS sum to form the (RS) tile's contribution to J_{PQ}.
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        const auto [start, stop] = sgchol::thread_start_stop(PQ_tile_inds.size(), tid, nthreads);
        //const auto [start, stop] = sgchol::thread_start_stop(energy_based_J_ntile, tid, nthreads);
        std::vector<double> eri_wspace(max_sqb_size, 0.0); // workspace for the thread's ERI evaluations
        double t_eri_lookup_thread = 0.0;
        for (size_t PQ_tile_ind = start; PQ_tile_ind < stop; PQ_tile_ind++) {

            //break; // TEMPORARY DISABLING OF J BUILD WHILE DEBUGGING
            
            // get the tile indices
            //const size_t P = sorted_rsrs_dm_tiles.at(PQ_tile_ind).second.first;  // tile row index
            //const size_t Q = sorted_rsrs_dm_tiles.at(PQ_tile_ind).second.second; // tile column index
            const size_t P = PQ_tile_inds.at(PQ_tile_ind).first; // tile row index
            const size_t Q = PQ_tile_inds.at(PQ_tile_ind).second; // tile column index
            
            // get the begins, ends, and lengths for the J^{PQ} tile
            const size_t p_beg = aotg.TGO_beg(P);
            const size_t p_end = aotg.TGO_end(P);
            const size_t p_len = p_end - p_beg;
            const size_t q_beg = aotg.TGO_beg(Q);
            const size_t q_end = aotg.TGO_end(Q);
            const size_t q_len = q_end - q_beg;

            // get this thread's workspace
            std::vector<double> & workspace = *(thread_workspaces.at(tid));

            // zero out the workspace we will use to hold J^{PQ}
            if ( 3 * p_len * q_len > workspace.size() ) {
                std::cerr << "error in local_rhf_jk_build: workspace size is smaller than expected in J build" << std::endl;
                throw std::runtime_error("error in local_rhf_jk_build: workspace size is smaller than expected in J build");
            }
            std::fill(workspace.begin(), workspace.begin() + p_len * q_len, 0.0);

            // get the maximum sqrt( (pq|pq) ) value for this tile
            const double max_sqrt_pqpq = d_eri_max_sqrt_tile_by_tile.at(P + ntg * Q);
            if ( max_sqrt_pqpq < 0.0 ) {
                std::cerr << "error in local_rhf_jk_build: found negative max_sqrt_pqpq value for a J tile" << std::endl;
                throw std::runtime_error("error in local_rhf_jk_build: found negative max_sqrt_pqpq value for a J tile");
            }

            // get the tolerance adjusted for the sqrt pqpq value
            const double tol_adjusted = (max_sqrt_pqpq > 0.0 ? tol / max_sqrt_pqpq : 1.0e100);

            // Use the CS bound and std::lower_bound to estimate where to truncate the RS sum (should take log(number of DM tiles) time)
            auto c_end = std::upper_bound(cumulative_rsrs_dm_sums.begin(), cumulative_rsrs_dm_sums.end(), tol_adjusted, std::greater<double>());

            if (verbose) {
                #pragma omp critical
                {
                    //std::cout << "thread " << tid << " is processing PQ_tile_ind " << PQ_tile_ind
                    //        << ", for which P = " << P << " and Q = " << Q << std::endl;
                    std::cout << "thread " << tid << " for J tile ("
                            << P << ", " << Q << "): max_sqrt_pqpq = " << max_sqrt_pqpq
                            << ", tol_adjusted = " << tol_adjusted
                            << ", will include " << std::distance(cumulative_rsrs_dm_sums.begin(), c_end)
                            << " of " << cumulative_rsrs_dm_sums.size() << " possible RS tiles in the sum"
                            << std::endl;
                }
            }

            // loop over the RS tiles that are not truncated
            int pq_swapped = -1;
            auto c_it = cumulative_rsrs_dm_sums.begin();
            for ( auto it = sorted_rsrs_dm_tiles.cbegin(); c_it != c_end; it++, c_it++ ) {

                // get the tile indices
                const size_t R = it->second.first;  // tile row index
                const size_t S = it->second.second; // tile column index

                // The contribution from (PQ|RS) gamma^{RS} is the same as that from (PQ|SR) gamma^{SR}.
                // For R > S, we double the contribution to account for this.
                // We can then skip the R < S cases.
                if ( R < S ) continue;
                const double alpha = (R == S ? 1.0 : 2.0);

                // Note: this way of threading may lead to multiple threads trying to
                // evaluate the same ERI tile at the same time.  For example, if one
                // thread is working on J^{11} and another on J^{12}, then one may go
                // for (11|12) while the other goes for (12|11).  Both of these
                // try to the same underlying tile (11|12) since the ERI vault
                // only stores the non-redundant tiles.
                // As long as such collisions are rare, it should be okay.
                // For now you have an error check in the ERI vault that will
                // catch if two threads try to evaluate the same tile at the same time.

                // get a reference to the integral tile (PQ|RS)
                auto t_eri_lookup_start = std::chrono::high_resolution_clock::now();
                const auto tile_view = eri_vault.get_tile(P, Q, R, S, &eri_wspace, careful_eri_lookup);
                const SparseTileERI & eri_tile = *tile_view.p;
                auto t_eri_lookup_end = std::chrono::high_resolution_clock::now();
                t_eri_lookup_thread += std::chrono::duration<double>(t_eri_lookup_end - t_eri_lookup_start).count();

                // get a reference to the density matrix tile gamma^{RS}
                const SparseTile2DCC & dm_tile = *it->first.second;

                // print some debug info
                if (verbose) {
                    #pragma omp critical
                    {
                        std::cout << "thread " << tid << " J build: processing integral tile ("
                                  << P << ", " << Q << ", " << R << ", " << S << ") "
                                  << std::endl;
                    }
                }

                // get the begins, ends, and lengths for the density matrix tile
                const size_t r_beg = dm_tile.beg(0);
                const size_t r_end = dm_tile.end(0);
                const size_t r_len = r_end - r_beg;
                const size_t s_beg = dm_tile.beg(1);
                const size_t s_end = dm_tile.end(1);
                const size_t s_len = s_end - s_beg;

                // ensure the ERI tile dimensions match
                if ( ! tile_view.check_begs_ends(p_beg, p_end, q_beg, q_end, r_beg, r_end, s_beg, s_end) ) {
                    #pragma omp critical
                    {
                            std::cerr << "error in local_rhf_jk_build: incorrect tile ranges during J build for ERI tile ("
                                    << P << ", " << Q << ", " << R << ", " << S << ") " << std::endl;
                            std::cerr << "swap_pq = " << tile_view.k.swap_pq << std::endl;
                            std::cerr << "swap_rs = " << tile_view.k.swap_rs << std::endl;
                            std::cerr << "swap_pqrs = " << tile_view.k.swap_pqrs << std::endl;
                            std::cerr << "p_beg, p_end = " << p_beg << ", " << p_end << std::endl;
                            std::cerr << "q_beg, q_end = " << q_beg << ", " << q_end << std::endl;
                            std::cerr << "r_beg, r_end = " << r_beg << ", " << r_end << std::endl;
                            std::cerr << "s_beg, s_end = " << s_beg << ", " << s_end << std::endl;
                            throw std::runtime_error("error in local_rhf_jk_build: incorrect tile ranges during J build");
                    }
                }

                // get a pointer to the density matrix tile data, transposing the data if necessary
                const double * dm_tile_data = dm_tile.data();
                if ( tile_view.k.swap_rs ) {
                    if ( p_len * q_len + r_len * s_len > workspace.size() ) {
                        std::cerr << "error in local_rhf_jk_build: workspace size is smaller than expected when transposing DM tile in J build" << std::endl;
                        throw std::runtime_error("error in local_rhf_jk_build: workspace size is smaller than expected when transposing DM tile in J build");
                    }
                    double * wptr = workspace.data() + p_len * q_len;
                    dm_tile_data = wptr;
                    for ( size_t r = 0; r < r_len; r++ )
                    for ( size_t s = 0; s < s_len; s++ ) {
                        const size_t cmpd = dm_tile.cmpd_index(r, s);
                        if (cmpd >= dm_tile.size()) {
                            std::cerr << "error in local_rhf_jk_build: cmpd index out of range when transposing DM tile in J build" << std::endl;
                            throw std::runtime_error("error in local_rhf_jk_build: cmpd index out of range when transposing DM tile in J build");
                        }
                        wptr[s + r * s_len] = dm_tile.data()[cmpd];
                    }
                }

                // Form the following contribution to J^{PQ}:
                //     sum_{rs in RS} (pq|rs) DM^{RS}_{rs}
                if ( tile_view.k.swap_pqrs ) {
                    sgchol::blas::dgemm('N', 'N', 1, p_len * q_len, r_len * s_len, alpha,
                                        dm_tile_data, 1,
                                        eri_tile.data(), r_len * s_len,
                                        1.0, workspace.data(), 1);
                } else {
                    sgchol::blas::dgemm('N', 'N', p_len * q_len, 1, r_len * s_len, alpha,
                                        eri_tile.data(), p_len * q_len,
                                        dm_tile_data, r_len * s_len,
                                        1.0, workspace.data(), p_len * q_len);
                }

                // record whether P and Q were swapped for this tile
                if ( pq_swapped < 0 ) {
                    pq_swapped = ( tile_view.k.swap_pq ? 1 : 0 );
                } else if ( pq_swapped != (tile_view.k.swap_pq ? 1 : 0) ) {
                    std::cerr << "error in local_rhf_jk_build: found inconsistent pq swap status for integral tiles during J build" << std::endl;
                    throw std::runtime_error("error in local_rhf_jk_build: inconsistent pq swap status for integral tiles during J build");
                }

            } // end loop over RS tiles that are not truncated

            // nothing to do if no tiles were included in the sum
            if (pq_swapped < 0) continue;

            // get the vectorized 1-norm and max element abs of the J^{PQ} tile we just computed
            double j_pq_vnrm1 = 0.0;
            double j_pq_max_abs = 0.0;
            for ( size_t q = 0; q < q_len; q++ ) { // loop over 2nd AO index in tile
            for ( size_t p = 0; p < p_len; p++ ) { // loop over 1st AO index in tile
                j_pq_vnrm1 += std::abs( workspace.at(p + q * p_len) );
                j_pq_max_abs = std::max( j_pq_max_abs, std::abs( workspace.at(p + q * p_len) ) );
            } }
            if (verbose) {
                #pragma omp critical
                {
                    std::cout << "thread " << tid << " for J tile ("
                            << P << ", " << Q << "): vectorized 1-norm of JPQ = "
                            << std::setprecision(2) << std::scientific << j_pq_vnrm1
                            << "        max abs element of JPQ = "
                            << std::setprecision(2) << std::scientific << j_pq_max_abs
                            << std::endl;
                }
            }

            // place the computed J^{PQ} tile in the appropriate places in the full J matrix
            if (pq_swapped) {
                for ( size_t q = 0; q < q_len; q++ ) // loop over 2nd AO index in tile
                for ( size_t p = 0; p < p_len; p++ ) // loop over 1st AO index in tile
                    J[(p_beg + p) + nao * (q_beg + q)] = workspace.at(q + p * q_len);
            } else {
                for ( size_t q = 0; q < q_len; q++ ) // loop over 2nd AO index in tile
                for ( size_t p = 0; p < p_len; p++ ) // loop over 1st AO index in tile
                    J[(p_beg + p) + nao * (q_beg + q)] = workspace.at(p + q * p_len);
            }
            if ( P != Q ) { // if not on the diagonal, also place in the symmetric location
                if (pq_swapped) {
                    for ( size_t p = 0; p < p_len; p++ ) // loop over 1st AO index in tile
                    for ( size_t q = 0; q < q_len; q++ ) // loop over 2nd AO index in tile
                        J[(q_beg + q) + nao * (p_beg + p)] = workspace.at(q + p * q_len);
                } else {
                    for ( size_t p = 0; p < p_len; p++ ) // loop over 1st AO index in tile
                    for ( size_t q = 0; q < q_len; q++ ) // loop over 2nd AO index in tile
                        J[(q_beg + q) + nao * (p_beg + p)] = workspace.at(p + q * p_len);
                }
            }

        } // end loop over this thread's PQ tiles

        // add this thread's ERI lookup time to the total
        #pragma omp critical
        {
            t_eri_lookup_avg += t_eri_lookup_thread / double(nthreads);
        }

    } // end parallel region for J build

    // build sorted arrays of the columns of d_eri_max_sqrt_tile_by_tile
    std::vector<std::pair<double,size_t> > col_sorted_max_sqrt_pqpq(ntg*ntg);
    for (size_t Q = 0; Q < ntg; Q++) {
        for (size_t P = 0; P < ntg; P++)
          col_sorted_max_sqrt_pqpq.at(P + Q * ntg) = std::make_pair(d_eri_max_sqrt_tile_by_tile.at(P + Q * ntg), P);
        std::sort(col_sorted_max_sqrt_pqpq.begin() + ntg*Q, col_sorted_max_sqrt_pqpq.begin() + ntg*(Q+1),
                  std::greater<std::pair<double,size_t> >());
    }

    // Note: the maximum sqrt(pq|pq) in the Q-th column of tiles can be accessed via:
    //    col_sorted_max_sqrt_pqpq.at(0 + Q*ntg).first

    // get reverse sums along the columns
    std::vector<double> col_rsums_max_sqrt_pqpq(ntg*ntg);
    for (size_t Q = 0; Q < ntg; Q++) {
        double sum = 0.0;
        for (size_t P = ntg - 1; ntg > 0; P--) {
            sum += col_sorted_max_sqrt_pqpq.at(P + Q * ntg).first;
            col_rsums_max_sqrt_pqpq.at(P + Q * ntg) = sum;
            if ( P == 0 ) break;
        }
    }

    // print info about column-sorted max tile sqrt(pq|pq) values and their reverse sums
    if (verbose) {
        std::cout << "\nPrinting column-sorted max tile sqrt(pq|pq) values and their reverse sums." << std::endl;
        std::cout << "Each entry is 3 numbers: tile row index, sqrt(max(pq|pq)), reverse sum" << std::endl;
        for (size_t P = 0; P < ntg; P++) {
            for (size_t Q = 0; Q < ntg; Q++)
                std::cout << "         " << col_sorted_max_sqrt_pqpq.at(P + Q * ntg).second
                          << std::setw(24) << std::setprecision(12) << std::scientific
                          << col_sorted_max_sqrt_pqpq.at(P + Q * ntg).first
                          << " " << std::setw(24) << std::setprecision(12) << std::scientific
                          << col_rsums_max_sqrt_pqpq.at(P + Q * ntg);
            std::cout << std::endl;
        }
    }

    // get the largest vnorm1 among all density matrix tiles
    const double max_vnorm1 = sorted_dm_tiles.at(0).first.first;

    // ensure that d_eri_max_sqrt_tile_by_tile is a symmetric matrix
    for ( size_t q = 0; q < ntg; q++ ) {
    for ( size_t p = 0; p < q; p++ ) {
        if ( d_eri_max_sqrt_tile_by_tile.at(p + ntg * q) != d_eri_max_sqrt_tile_by_tile.at(q + ntg * p) ) {
            std::cerr << "error in local_rhf_jk_build: d_eri_max_sqrt_tile_by_tile is not symmetric" << std::endl;
            throw std::runtime_error("error in local_rhf_jk_build: d_eri_max_sqrt_tile_by_tile is not symmetric");
        }
    } }

    // Now the exchange (K) build.  P, Q, R, S label tile indices in the pseudocode.
    //
    //    K^{PQ}_{pq} = \sum_{RS} \sum_{rs in RS} (pr|qs) gamma^{RS}_{rs}
    //
    // For each K^{PQ} tile, we perform a 3-step screening of R and S indices.
    //
    // In the first screening, we use crude CS bounding and the largest vectorized 1-norm of a DM tile
    // to identify and set aside R indices that can be safely neglected at the given error tolerance.
    // The same is done for S indices.  When dealing with the R indices, this first screening uses the following:
    //
    //               B^{QS} = max_{q in Q, s in S} sqrt( (qs|qs) )    // d_eri_max_sqrt_tile_by_tile
    //               V^{RS} = sum_{r in R, s in S} |gamma^{RS}_{rs}|  // The vectorized 1-norm for the RS tile of the DM
    //               For p in P, q in Q, r in R, and s in S, we have:
    //                 (pr|qs) <= B^{PR} * B^{QS} <= B^{PR} * max_{S} B^{QS}
    //          K^{PQ}_{pq} <= ( max_{S} B^{QS} ) * \sum_{RS} B^{PR} * V^{RS}
    //                      <= ( max_{S} B^{QS} ) * ( max_{R,S} V^{RS} ) * ntg * \sum_{R} B^{PR} <= tol
    //         \sum_{R} B^{PR} <= tol / ( ( max_{S} B^{QS} ) * ( max_{R,S} V^{RS} ) * ntg )
    //
    // We throw away the R indices corresponding to the largest set of the smallest B^{PR} values that satisfy this bound.
    // We repeat the same procedure for the S indices, in which ( max_{R} B^{PR} ) replaces ( max_{S} B^{QS} ).
    //
    //
    // In the second screening, we form all of the pairs of retained R and S indices from the first screening,
    // and evaluate each pair's contribution to the following bound.
    //
    //          K^{PQ}_{pq} <= \sum_{RS} B^{PR} * B^{QS} * V^{RS} <= tol
    //
    // We throw away RS pairs corresponding to the largest set of the smallest elements of this sum that will satisfy the bound.
    //
    //
    // In the third screening, we use the bound
    //
    //                   BB^{Pr} = max_{p in P} sqrt( (pr|pr) )  // The maximum sqrt diagonal ERI when the first AO index is
    //                                                           // in tile P and the second AO index is r.
    //          K^{PQ}_{pq} <= \sum_{RS} \sum_{r in R, s in S} BB^{Pr} * BB^{Qs} * |gamma^{RS}_{rs}| <= tol
    //
    // We throw away RS pairs corresponding to the largest set of the smallest elements of this sum over RS that will satisfy the bound.
    //
    // Note: since we perform a series of three screenings, it would be possible for the error being made in K^{PQ} to be
    //       as large as 3 * tol if we used tol directly.  For this reason, we use tol/3 in each of the three screenings.
    #pragma omp parallel
    {
        
        // different threads build different K^{PQ} tiles
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        const auto [start, stop] = sgchol::thread_start_stop(PQ_tile_inds.size(), tid, nthreads);
        std::vector<double> eri_wspace(max_sqb_size, 0.0); // workspace for the thread's ERI evaluations
        double t_eri_lookup_thread = 0.0;
        for (size_t PQ_tile_ind = start; PQ_tile_ind < stop; PQ_tile_ind++) {

            // get the tile indices
            const size_t P = PQ_tile_inds.at(PQ_tile_ind).first; // tile row index
            const size_t Q = PQ_tile_inds.at(PQ_tile_ind).second; // tile column index

            // get the begins, ends, and lengths for the J^{PQ} tile
            const size_t p_beg = aotg.TGO_beg(P);
            const size_t p_end = aotg.TGO_end(P);
            const size_t p_len = p_end - p_beg;
            const size_t q_beg = aotg.TGO_beg(Q);
            const size_t q_end = aotg.TGO_end(Q);
            const size_t q_len = q_end - q_beg;

            // Function that performs initial R and S index culling.
            // Note that we employ std::upper_bound to exploit its O(log(N)) time complexity.
            // Thus, one call to init_cull should take O(log(ntg)) time, assuming that only
            // O(1) indices actually survive the cull.
            auto init_cull = [&] (const size_t QQ) -> std::vector<size_t> {
                std::vector<size_t> non_neg;
                const double tol_adjusted = tol / ( 3.0 * double(ntg) * col_sorted_max_sqrt_pqpq.at(QQ*ntg).first * max_vnorm1 );
                auto end = std::upper_bound(col_rsums_max_sqrt_pqpq.begin()+ntg*QQ, col_rsums_max_sqrt_pqpq.begin()+ntg*(QQ+1),
                                            tol_adjusted, std::greater<double>());
                auto x = col_rsums_max_sqrt_pqpq.begin() + ntg*QQ;
                for (auto it = col_sorted_max_sqrt_pqpq.begin() + ntg*QQ; x != end; it++, x++)
                    non_neg.push_back(it->second);
                return non_neg;
            };

            // make an initial culling of R indices and S indices
            const std::vector<size_t> non_neg_R = init_cull(Q);
            const std::vector<size_t> non_neg_S = init_cull(P);

            // print info on which R and S values survived the first cull
            if (verbose) {
                #pragma omp critical
                {
                    std::cout << "\nthread " << tid << " K(" << P << ", " << Q << ") R and S values after first index culling:" << std::endl;
                    std::cout << "R: ";
                    for (const auto x : non_neg_R) std::cout << " " << x;
                    std::cout << "\nS: ";
                    for (const auto x : non_neg_S) std::cout << " " << x;
                    std::cout << std::endl;
                }
            }

            // for each pair of retained R and S indices, get a simple bound on its contribution to K^{PQ}
            std::vector<std::pair<double,std::pair<size_t,size_t> > > RS_simple_bounds;
            for ( const size_t S : non_neg_S ) {
            for ( const size_t R : non_neg_R ) {
                const size_t cmpd_RS = R + S * ntg;
                const double bound = d_eri_max_sqrt_tile_by_tile.at(R + ntg * P) * d_eri_max_sqrt_tile_by_tile.at(S + ntg * Q) * dm_tile_vnrm1s.at(cmpd_RS);
                RS_simple_bounds.push_back( std::make_pair(bound, std::make_pair(R,S)) );
            } }

            // Use the smallest-to-end-with-sum-cap function to set the initial truncation of the RS sum
            std::vector<std::pair<double,size_t> > RS_reordering;
            auto RS_m = [] (const std::pair<double,std::pair<size_t,size_t> > & x) { return x.first; }; // accessor for the bound value
            const size_t ntokeep_init = RS_simple_bounds.size() - sgchol::smallest_to_end_with_sum_cap(RS_simple_bounds, RS_reordering, tol/3.0, RS_m);
            if (verbose) {
                #pragma omp critical
                {
                    std::cout << "\nthread " << tid << " K(" << P << ", " << Q << ") partitioning of RS_simple_bounds" << std::endl;
                    for (size_t RS_i = 0; RS_i < RS_simple_bounds.size(); RS_i++) {
                        const size_t RS_index = RS_reordering.at(RS_i).second;
                        std::cout << "R = " << std::setw(6) << RS_simple_bounds.at(RS_index).second.first
                                  << ", S = " << std::setw(6) << RS_simple_bounds.at(RS_index).second.second
                                  << ", bound = " << std::setw(24) << std::setprecision(12) << std::scientific << RS_simple_bounds.at(RS_index).first
                                  << std::setw(9) << (RS_i < ntokeep_init ? "KEEP" : "DISCARD") << std::endl;
                    }
                }
            }

            // For each RS pair that survived the initial truncation, get a more accurate bound
            std::vector<std::pair<double,std::pair<size_t,size_t> > > RS_better_bounds(ntokeep_init);
            for (size_t RS_i = 0; RS_i < ntokeep_init; RS_i++) {
                
                // get the R and S tile indices
                const size_t RS_index = RS_reordering.at(RS_i).second;
                const size_t R = RS_simple_bounds.at(RS_index).second.first;
                const size_t S = RS_simple_bounds.at(RS_index).second.second;
                const size_t cmpd_RS = R + S * ntg;

                // get the density matrix tile gamma^{RS}
                const SparseTile2DCC & dm_tile = dm_tiles.at(cmpd_RS);

                // Evaluate a tighter bound on the contribution from this RS pair.
                // Note: this bound will give zero if the DM tile is empty, although
                //       that case shouldn't arise since empty tiles should already
                //       have been set aside since their vectorized 1-norms are zero.
                const size_t r_beg = dm_tile.beg(0);
                const size_t r_end = dm_tile.end(0);
                const size_t s_beg = dm_tile.beg(1);
                const size_t s_end = dm_tile.end(1);
                double x = 0.0;
                for ( size_t s = s_beg; s < s_end; s++ )
                for ( size_t r = r_beg; r < r_end; r++ )
                    x +=   d_eri_max_sqrt_AO_by_tile.at(r + nao * P)
                         * d_eri_max_sqrt_AO_by_tile.at(s + nao * Q)
                         * std::abs(dm_tile.data()[dm_tile.cmpd_index(r - r_beg, s - s_beg)]);
                RS_better_bounds.at(RS_i) = std::make_pair(x, std::make_pair(R,S));

            }

            // Use these better bounds and the smallest-to-end-with-sum-cap function to attempt a tighter truncation of the RS sum.
            const size_t ntokeep_final = ntokeep_init - sgchol::smallest_to_end_with_sum_cap(RS_better_bounds, RS_reordering, tol/3.0, RS_m);
            if (verbose) {
                #pragma omp critical
                {
                    std::cout << "\nthread " << tid << " K(" << P << ", " << Q << ") partitioning of RS_better_bounds" << std::endl;
                    for (size_t RS_i = 0; RS_i < RS_better_bounds.size(); RS_i++) {
                        const size_t RS_index = RS_reordering.at(RS_i).second;
                        std::cout << "R = " << std::setw(6) << RS_better_bounds.at(RS_index).second.first
                                  << ", S = " << std::setw(6) << RS_better_bounds.at(RS_index).second.second
                                  << ", bound = " << std::setw(24) << std::setprecision(12) << std::scientific << RS_better_bounds.at(RS_index).first
                                  << std::setw(9) << (RS_i < ntokeep_final ? "KEEP" : "DISCARD") << std::endl;
                    }
                }
            }

            //std::cout << std::endl;
            //std::cout << "WARNING: K build is not screening RS pairs!!!" << std::endl;
            //std::cout << "WARNING: K build is not screening RS pairs!!!" << std::endl;
            //std::cout << "WARNING: K build is not screening RS pairs!!!" << std::endl;
            //std::cout << std::endl;
            //std::vector<std::pair<double,std::pair<size_t,size_t> > > RS_all(ntg*ntg);
            //for ( size_t S = 0; S < ntg; S++ ) {
            //for ( size_t R = 0; R < ntg; R++ ) {
            //    RS_all.at(R + S * ntg) = std::make_pair(1.0, std::make_pair(R,S));
            //} }

            // get this thread's workspace
            std::vector<double> & workspace = *(thread_workspaces.at(tid));

            // zero out the workspace we will use to hold K^{PQ}
            std::fill(workspace.begin(), workspace.begin() + p_len * q_len, 0.0);

            // loop over the RS pairs that were not truncated
            for (size_t RS_i = 0; RS_i < ntokeep_final; RS_i++) {
            // when not testing, loop max should be ntokeep_final
                
                // get the R and S tile indices
                const size_t RS_index = RS_reordering.at(RS_i).second;
                const size_t R = RS_better_bounds.at(RS_index).second.first;
                const size_t S = RS_better_bounds.at(RS_index).second.second;
                //const size_t R = RS_all.at(RS_i).second.first;
                //const size_t S = RS_all.at(RS_i).second.second;
                const size_t cmpd_RS = R + S * ntg;

                // get the density matrix tile gamma^{RS}
                const SparseTile2DCC & dm_tile = dm_tiles.at(cmpd_RS);

                // get the ERI tile (PR|QS)
                auto t_eri_lookup_start = std::chrono::high_resolution_clock::now();
                const auto tile_view = eri_vault.get_tile(P, R, Q, S, &eri_wspace, careful_eri_lookup);
                const SparseTileERI & eri_tile = *tile_view.p;
                auto t_eri_lookup_end = std::chrono::high_resolution_clock::now();
                t_eri_lookup_thread += std::chrono::duration<double>(t_eri_lookup_end - t_eri_lookup_start).count();

                // get the begins, ends, and lengths for the density matrix tile
                const size_t r_beg = dm_tile.beg(0);
                const size_t r_end = dm_tile.end(0);
                const size_t r_len = r_end - r_beg;
                const size_t s_beg = dm_tile.beg(1);
                const size_t s_end = dm_tile.end(1);
                const size_t s_len = s_end - s_beg;

                // ensure the ERI tile dimensions match
                if ( ! tile_view.check_begs_ends(p_beg, p_end, r_beg, r_end, q_beg, q_end, s_beg, s_end) ) {
                    std::cerr << "error in local_rhf_jk_build: incorrect tile ranges during K build for ERI tile ("
                              << P << ", " << Q << ", " << R << ", " << S << ") " << std::endl;
                    throw std::runtime_error("error in local_rhf_jk_build: incorrect tile ranges during K build");
                }

                // Perform the sum over r and s, adding the contribution to our workspace for K^{PQ}.
                // In the 8 possible orderings of the ERI tile indices in memory, note that:
                //     tile_view.k.swap_pqrs tells us whether PR and QS have been swapped
                //     tile_view.k.swap_pq   tells us whether P and R have been swapped
                //     tile_view.k.swap_rs   tells us whether Q and S have been swapped
                if ( tile_view.k.swap_pqrs ) {

                    // for holding a row of the density matrix tile contiguously in memory
                    double * const temp_dm_row = workspace.data() + p_len * q_len;

                    // for holding contributions to a row of K^{PQ} contiguously in memory
                    double * const temp_KPQ_row = temp_dm_row + s_len;

                    // simple function for filling a density matrix row contiguously into memory
                    auto get_contig_dm_row = [temp_dm_row, s_len, r_len, &dm_tile] (const size_t r) {
                        const double * const dm_data = dm_tile.data();
                        for (size_t s = 0; s < s_len; s++)
                            temp_dm_row[s] = dm_data[r + s * r_len];
                        return temp_dm_row;
                    };

                    // simple function for adding a contiguously stored contribution to a row of K^{PQ}
                    auto add_KPQ_row = [temp_KPQ_row, p_len, q_len, &workspace] (const size_t p) {
                        for (size_t q = 0; q < q_len; q++)
                            workspace[p + q * p_len] += temp_KPQ_row[q];
                    };

                    if ( tile_view.k.swap_rs ) {

                        if ( tile_view.k.swap_pq ) {

                            // yes swap_pq, yes swap_rs, yes swap_pqrs
                            // ERI ordering in the tile's memory is (SQ|RP)
                            for (size_t p = 0; p < p_len; p++) {
                                std::fill(temp_KPQ_row, temp_KPQ_row + q_len, 0.0);
                                for (size_t r = 0; r < r_len; r++)
                                    sgchol::blas::dgemm('N', 'N', 1, q_len, s_len, 1.0,
                                                        get_contig_dm_row(r), 1,
                                                        eri_tile.data() + q_len * s_len * ( r + p * r_len ), s_len,
                                                        1.0, temp_KPQ_row, 1);
                                add_KPQ_row(p);
                            }

                        } else { // ! swap_pq

                            // no swap_pq, yes swap_rs, yes swap_pqrs
                            // ERI ordering in the tile's memory is (SQ|PR)
                            for (size_t r = 0; r < r_len; r++) {
                                get_contig_dm_row(r);
                                for (size_t p = 0; p < p_len; p++) {
                                    sgchol::blas::dgemm('N', 'N', 1, q_len, s_len, 1.0,
                                                        temp_dm_row, 1,
                                                        eri_tile.data() + q_len * s_len * ( p + r * p_len ), s_len,
                                                        0.0, temp_KPQ_row, 1);
                                    add_KPQ_row(p);
                                }
                            }

                        } // end if swap_pq

                    } else { // ! swap_rs

                        if ( tile_view.k.swap_pq ) {

                            // yes swap_pq, no swap_rs, yes swap_pqrs
                            // ERI ordering in the tile's memory is (QS|RP)
                            for (size_t p = 0; p < p_len; p++) {
                                std::fill(temp_KPQ_row, temp_KPQ_row + q_len, 0.0);
                                for (size_t r = 0; r < r_len; r++)
                                    sgchol::blas::dgemm('N', 'N', q_len, 1, s_len, 1.0,
                                                        eri_tile.data() + q_len * s_len * ( r + p * r_len ), q_len,
                                                        get_contig_dm_row(r), s_len,
                                                        1.0, temp_KPQ_row, q_len);
                                add_KPQ_row(p);
                            }

                        } else { // ! swap_pq

                            // no swap_pq, no swap_rs, yes swap_pqrs
                            // ERI ordering in the tile's memory is (QS|PR)
                            for (size_t r = 0; r < r_len; r++) {
                                get_contig_dm_row(r);
                                for (size_t p = 0; p < p_len; p++) {
                                    sgchol::blas::dgemm('N', 'N', q_len, 1, s_len, 1.0,
                                                        eri_tile.data() + q_len * s_len * ( p + r * p_len ), q_len,
                                                        temp_dm_row, s_len,
                                                        0.0, temp_KPQ_row, q_len);
                                    add_KPQ_row(p);
                                }
                            }

                        } // end if swap_pq

                    } // end if swap_rs

                } else { // ! swap_pqrs

                    if ( tile_view.k.swap_rs ) {

                        if ( tile_view.k.swap_pq ) {

                            // yes swap_pq, yes swap_rs, no swap_pqrs
                            // ERI ordering in the tile's memory is (RP|SQ)
                            for (size_t q = 0; q < q_len; q++)
                            for (size_t s = 0; s < s_len; s++)
                                sgchol::blas::dgemm('N', 'N', 1, p_len, r_len, 1.0,
                                                    dm_tile.data() + r_len * s, 1,
                                                    eri_tile.data() + p_len * r_len * ( s + q * s_len ), r_len,
                                                    1.0, workspace.data() + p_len * q, 1);

                        } else { // ! swap_pq

                            // no swap_pq, yes swap_rs, no swap_pqrs
                            // ERI ordering in the tile's memory is (PR|SQ)
                            for (size_t q = 0; q < q_len; q++)
                            for (size_t s = 0; s < s_len; s++)
                                sgchol::blas::dgemm('N', 'N', p_len, 1, r_len, 1.0,
                                                    eri_tile.data() + p_len * r_len * ( s + q * s_len ), p_len,
                                                    dm_tile.data() + r_len * s, r_len,
                                                    1.0, workspace.data() + p_len * q, p_len);

                        } // end if swap_pq

                    } else { // ! swap_rs

                        if ( tile_view.k.swap_pq ) {

                            // yes swap_pq, no swap_rs, no swap_pqrs
                            // ERI ordering in the tile's memory is (RP|QS)
                            for (size_t s = 0; s < s_len; s++)
                            for (size_t q = 0; q < q_len; q++)
                                sgchol::blas::dgemm('N', 'N', 1, p_len, r_len, 1.0,
                                                    dm_tile.data() + r_len * s, 1,
                                                    eri_tile.data() + p_len * r_len * ( q + s * q_len ), r_len,
                                                    1.0, workspace.data() + p_len * q, 1);

                        } else { // ! swap_pq

                            // no swap_pq, no swap_rs, no swap_pqrs
                            // ERI ordering in the tile's memory is (PR|QS)
                            for (size_t s = 0; s < s_len; s++)
                            for (size_t q = 0; q < q_len; q++)
                                sgchol::blas::dgemm('N', 'N', p_len, 1, r_len, 1.0,
                                                    eri_tile.data() + p_len * r_len * ( q + s * q_len ), p_len,
                                                    dm_tile.data() + r_len * s, r_len,
                                                    1.0, workspace.data() + p_len * q, p_len);

                        } // end if swap_pq

                    } // end if swap_rs

                } // end if swap_pqrs

            } // end loop over RS pairs that are not truncated

            // place the computed K^{PQ} tile in the appropriate places in the full K matrix
            for ( size_t q = q_beg; q < q_end; q++ ) // loop over 2nd AO index in tile
            for ( size_t p = p_beg; p < p_end; p++ ) // loop over 1st AO index in tile
                K[ p + nao * q ] = workspace[ (p - p_beg) + (q - q_beg) * p_len ];
            if ( P != Q ) { // if not on the diagonal, also place in the symmetric location
                for ( size_t p = p_beg; p < p_end; p++ ) // loop over 1st AO index in tile
                for ( size_t q = q_beg; q < q_end; q++ ) // loop over 2nd AO index in tile
                    K[ q + nao * p ] = workspace[ (p - p_beg) + (q - q_beg) * p_len ];
            }

        } // end loop over this thread's PQ tiles

        // add this thread's ERI lookup time to the total
        #pragma omp critical
        {
            t_eri_lookup_avg += t_eri_lookup_thread / double(nthreads);
        }

    } // end parallel region for K build

    // change J and K from TGO to OO
    std::vector<double> J_tgo(J, J + nao*nao);
    std::vector<double> K_tgo(K, K + nao*nao);
    for ( size_t q = 0; q < nao; q++ ) {
    for ( size_t p = 0; p < nao; p++ ) {
        J[p + nao * q] = J_tgo.at(aotg.ao_in_TGO_from_ao_in_OO(p) + nao * aotg.ao_in_TGO_from_ao_in_OO(q));
        K[p + nao * q] = K_tgo.at(aotg.ao_in_TGO_from_ao_in_OO(p) + nao * aotg.ao_in_TGO_from_ao_in_OO(q));
    } }

    // print the time in seconds the routine took
    const auto t_end_overall = std::chrono::high_resolution_clock::now();
    if (verbose) {
        const double elapsed = std::chrono::duration<double>(t_end_overall - t_start_overall).count();
        std::cout << "Total time for local J and K build: " << std::setprecision(6) << elapsed << " seconds" << std::endl;
        std::cout << "Average time a thread spent in ERI lookups: " << std::setprecision(6) << t_eri_lookup_avg << " seconds" << std::endl;
    }

}

} // end of namespace sgchol