/**
 * @file eri_vault.cpp
 * @brief Implementation of the ERIVault class for managing electron repulsion integrals
 */

#include <set>
#include <array>
#include <iomanip>
#include <chrono>
#include <omp.h>
#include "eri_vault.hpp"
#include "element_handling.hpp"
#include "libint_interface/li_interface.hpp"

/**
 * @brief Struct for managing locks used to ensure thread-safe access to ERI tiles in the ERIVault.
 */
struct sgchol::ERIVaultLockManager {

    std::vector<omp_lock_t> m_tile_locks; //<! locks used for preventing threads from working on the same tile at the same time

    std::map<size_t, omp_lock_t*> m_locks_in_use; //<! keeps track of which locks are currently in use

    std::vector<omp_lock_t*> m_free_locks; //<! keeps track of which locks are currently free

    std::vector<omp_lock_t*> m_threads_locks; //<! keeps track of which locks are owned by which threads

    /**
     * @brief Initialize the locks and related data structures used to manage thread-safe access to tiles in the vault.
     */
    void init_locks() {
        if ( m_tile_locks.size() != 0 || m_free_locks.size() != 0 || m_threads_locks.size() != 0 || m_locks_in_use.size() != 0 ) {
            std::cerr << "Error in ERIVault::LockManager::init_locks: some of the lock data structures were not empty" << std::endl;
            throw std::runtime_error("Error in ERIVault::LockManager::init_locks: some of the lock data structures were not empty");
        }
        int nthreads = 1;
        #pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            if ( tid == 0 ) nthreads = omp_get_num_threads();
        }
        m_tile_locks.resize(nthreads+1);
        for ( size_t i = 0; i < m_tile_locks.size(); ++i )
            omp_init_lock(&m_tile_locks.at(i));
        for ( size_t i = 0; i < nthreads; ++i )
            m_free_locks.push_back(&m_tile_locks.at(i));
        m_threads_locks.assign(nthreads, nullptr);
    }

    /**
     * @brief Destroy the locks and clear out the related data structures used to manage thread-safe access to tiles in the vault.
     */
    void destroy_locks() {
        if ( m_locks_in_use.size() != 0 ) {
            std::cerr << "Error in ERIVault::LockManager::destroy_locks: some locks are still in use" << std::endl;
            throw std::runtime_error("Error in ERIVault::LockManager::destroy_locks: some locks are still in use");
        }
        m_free_locks.clear();
        for ( size_t i = 0; i < m_threads_locks.size(); ++i ) {
            if ( m_threads_locks.at(i) != nullptr ) {
                std::cerr << "Error in ERIVault::LockManager::destroy_locks: thread " << i << " is still using a lock" << std::endl;
                throw std::runtime_error("Error in ERIVault::LockManager::destroy_locks: some threads are still using locks");
            }
        }
        m_threads_locks.clear();
        for ( size_t i = 0; i < m_tile_locks.size(); ++i )
            omp_destroy_lock(&m_tile_locks.at(i));
        m_tile_locks.clear();
    }

};

/**
 * @brief Destructor for the ERIVault class, which ensures that its locks are properly destroyed.
 */
sgchol::ERIVault::~ERIVault() {
    this->destroy_locks();
}

/**
 * @brief Resets the ERIVault, if necessary, using the given XYZ coordinates and basis set.
 * @param xyz The pyscf-style XYZ coordinates of the molecule in Angstroms.
 * @param basis The basis set to use (e.g. "cc-pvdz").
 */
void sgchol::ERIVault::reset(const std::string & xyz, const std::string & basis) {

    // reset the locks that we use to manage access to the tiles
    this->destroy_locks();
    this->init_locks();

    // extract the elements and coordinates from the xyz string
    std::vector<std::string> new_elems;
    std::vector<double> new_xyz;
    sgchol::pyscf_xyz_to_elems_and_positions(xyz, new_elems, new_xyz);

    // check whether the geometry or basis have changed
    const bool xyz_same = ( new_elems == m_elems && new_xyz == m_xyz );
    const bool basis_same = ( basis == m_basis );

    // if nothing has changed, then there is nothing to do
    if ( xyz_same && basis_same ) return;

    // save the new elements, coordinates, and basis
    m_elems = std::move(new_elems);
    m_xyz = std::move(new_xyz);
    m_basis = basis;

    // print the new geometry and basis
    std::cout << "\nResetting ERIVault." << std::endl;
    std::cout << "Basis set: " << m_basis << std::endl;
    std::cout << "Geometry (Angstroms):" << std::endl;
    for ( size_t i = 0; i < m_elems.size(); ++i ) {
        std::cout << "  " << std::setw(4) << m_elems.at(i) << " "
                  << std::setprecision(14) << std::scientific << std::setw(24) << m_xyz.at(3*i+0) << " "
                  << std::setprecision(14) << std::scientific << std::setw(24) << m_xyz.at(3*i+1) << " "
                  << std::setprecision(14) << std::scientific << std::setw(24) << m_xyz.at(3*i+2) << std::endl;
    }

    // clear out any stored ERI tiles
    m_eri_tile_map.clear();

    // update the AO tile grouper
    m_aotg_ptr.reset();
    m_aotg_ptr = std::make_unique<sgchol::AOTileGrouper>(xyz, basis);
    const size_t ntg = m_aotg_ptr->ntg(); // number of tile groups

    // reset the integral engine that will be used to compute ERI tiles
    if (m_engine_ptr) {
        m_engine_ptr->finalize_for_all_threads();
        m_engine_ptr.reset();
    }
    m_engine_ptr = get_libint_int_engine(pyscf_xyz_to_xyz_file_str(xyz), basis);
    m_engine_ptr->initialize_for_all_threads();

    // get the number of shells and the number of AOs
    m_nshell = m_engine_ptr->nshell();
    m_nao = m_engine_ptr->nao();

    // set up the mapping from OO AO indices to OO shell indices
    m_OO_ao_to_shell.assign(m_nao, 0);
    for ( size_t s = 0, ao_index = 0; s < m_nshell; ++s ) {
        const size_t n_aos_in_shell = m_engine_ptr->aos_in_shell(s);
        for ( size_t i = 0; i < n_aos_in_shell; ++i, ++ao_index ) {
            m_OO_ao_to_shell.at(ao_index) = s;
        }
    }

    // set up the mapping from TGO AO indices to TGO shell indices
    m_TGO_ao_to_shell.assign(m_nao, 0);
    for ( size_t s = 0, ao_index = 0; s < m_nshell; ++s ) {
        // the AO index in the TGO
        const size_t ao_index_OO = m_aotg_ptr->ao_in_OO_from_ao_in_TGO(ao_index);
        const size_t s_OO = m_OO_ao_to_shell.at(ao_index_OO);
        const size_t n_aos_in_shell = m_engine_ptr->aos_in_shell(s_OO);
        for ( size_t i = 0; i < n_aos_in_shell; ++i, ++ao_index ) {
            m_TGO_ao_to_shell.at(ao_index) = s;
        }
    }

    //// print these mappings
    //std::cout << "\nAO to shell mapping in the original ordering (OO):" << std::endl;
    //for ( size_t i = 0; i < m_nao; ++i )
    //    std::cout << "  AO " << std::setw(4) << i << " -> shell " << std::setw(4) << m_OO_ao_to_shell.at(i) << std::endl;
    //std::cout << "\nAO to shell mapping in the tile group ordering (TGO):" << std::endl;
    //for ( size_t i = 0; i < m_nao; ++i )
    //    std::cout << "  AO " << std::setw(4) << i << " -> shell " << std::setw(4) << m_TGO_ao_to_shell.at(i) << std::endl;
    //std::cout << std::endl;

    // set up the shell start/stop indices in the tile group ordering (TGO)
    m_TGO_shell_ss.assign(m_nshell + 1, 0);
    for ( size_t i = 0, last_shell = m_nao+1, ns = 0; i < m_nao; ++i ) {
        const size_t s = m_TGO_ao_to_shell.at(i);
        if ( s != last_shell ) {
            m_TGO_shell_ss.at(ns++) = i;
            last_shell = s;
        }
        if ( ns > m_nshell ) {
            std::cerr << "Error in ERIVault::reset: saw more shells than expected when setting up m_TGO_shell_ss" << std::endl;
            throw std::runtime_error("ERIVault::reset: saw more shells than expected when setting up m_TGO_shell_ss");
        }
    }
    m_TGO_shell_ss.back() = m_nao;

    // set up info about each tile's shells in the tile group ordering (TGO)
    m_TGO_tile_shells.clear();
    m_TGO_tile_sinfo.assign(ntg, std::make_pair(m_nao+1, m_nao+1)); // initialize to impossible values
    for ( size_t k = 0; k < ntg; ++k ) {
        const size_t ao_beg = m_aotg_ptr->TGO_beg(k);
        const size_t ao_end = m_aotg_ptr->TGO_end(k);
        const size_t start_index = m_TGO_tile_shells.size();
        size_t shell_count = 0;
        size_t prev_shell = m_nao + 1; // an impossible shell index
        for ( size_t p = ao_beg; p < ao_end; ++p ) {
            const size_t s = m_TGO_ao_to_shell.at(p);
            if ( s != prev_shell ) {
                m_TGO_tile_shells.push_back(s);
                shell_count++;
                prev_shell = s;
            }
        }
        m_TGO_tile_sinfo.at(k) = std::make_pair(start_index, shell_count);
    }

    // ensure that m_TGO_tile_shells holds the correct number of shells and that each appears just once
    if ( m_TGO_tile_shells.size() != m_nshell ) {
        std::cerr << "Error in ERIVault::reset: m_TGO_tile_shells should have had " << m_nshell << " entries, but instead has " << m_TGO_tile_shells.size() << std::endl;
        throw std::runtime_error("ERIVault::reset: m_TGO_tile_shells has the wrong number of entries");
    }
    if ( std::set<size_t>(m_TGO_tile_shells.begin(), m_TGO_tile_shells.end()).size() != m_nshell ) {
        std::cerr << "Error in ERIVault::reset: m_TGO_tile_shells has duplicate shell entries" << std::endl;
        throw std::runtime_error("ERIVault::reset: m_TGO_tile_shells has duplicate shell entries");
    }

    // double check that shells appear contiguously in the tile group ordering (TGO)
    {
        std::set<size_t> shells_seen;
        for ( size_t i = 0, last_shell = 2 * m_nao + 1; i < m_nao; ++i ) {
            const size_t s = m_TGO_ao_to_shell.at(i);
            if ( s != last_shell ) {
                if ( shells_seen.count(s) != 0 ) {
                    std::cerr << "Error in ERIVault::reset: shell " << s << " appears non-contiguously in the tile group ordering of AOs" << std::endl;
                    throw std::runtime_error("ERIVault::reset: shell appears non-contiguously in TGO");
                }
                shells_seen.insert(s);
                last_shell = s;
            }
        }
        if ( shells_seen.size() != m_nshell ) {
            std::cerr << "Error in ERIVault::reset: only saw " << shells_seen.size()
                      << " shells in the tile group ordering of AOs, but there should be " << m_nshell << " shells" << std::endl;
            throw std::runtime_error("ERIVault::reset: missing shells in TGO");
        }
    }

}

/**
 * @brief Gets a view into an ERI tile, first computing it and storing it if it was not already present.
 * @param pt The 1st tile group index.
 * @param qt The 2nd tile group index.
 * @param rt The 3rd tile group index.
 * @param st The 4th tile group index.
 * @param wptr Optional pointer to a vector to use for workspace (if nullptr, a temporary vector will be used).
 * @param careful Whether to do extra checks (e.g. using .at() instead of []).
 * @return A TileView struct holding a pointer to the tile and information about any symmetry swapping.
 */
sgchol::ERIVault::TileView sgchol::ERIVault::get_tile(const size_t pt, const size_t qt, const size_t rt, const size_t st, std::vector<double> * wptr, const bool careful) {

    // get a reference to the AO tile grouper
    const AOTileGrouper & aotg = this->aotg();

    // check that the tile group indices are valid
    std::array<size_t,4> tg_indices = {pt, qt, rt, st};
    for ( const auto tgi : tg_indices ) {
        if ( tgi >= aotg.ntg() ) {
            std::cerr << "Error in ERIVault::get_tile: tile group index " << tgi << " out of bounds" << std::endl;
            throw std::runtime_error("Error in ERIVault::get_tile: tile group index out of bounds");
        }
    }

    // determine the key for looking up this tile
    const TileKey tile_key(aotg.ntg(), pt, qt, rt, st);

    //#pragma omp critical
    //{
    //    std::cout << "A thread is about to try to acquire a lock for the (" << pt << "," << qt << "|" << rt << "," << st << ") tile." << std::endl;
    //}

    // acquire a lock related to this tile so that other threads will not try to compute it at the same time
    this->acquire_tile_lock(tile_key.key);

    //#pragma omp critical
    //{
    //    std::cout << "A thread has acquired a lock for the (" << pt << "," << qt << "|" << rt << "," << st << ") tile." << std::endl;
    //}

    // if we have already computed this tile, return a view into it that also has info about any symmetry swapping
    const sgchol::SparseTileERI * tile_ptr = nullptr;
    #pragma omp critical
    {
        const auto it = m_eri_tile_map.find(tile_key.key);
        if ( it != m_eri_tile_map.end() ) tile_ptr = it->second.get();
    }
    if ( tile_ptr ) {
        this->release_tile_lock(tile_key.key);
        return TileView{tile_key, tile_ptr};
    }

    // get the beginning and ending AO indices, in TGO, for the tile we will store, accounting for any symmetry swapping
    std::array<size_t,4> tile_begs, tile_ends;
    for ( size_t i = 0; i < 4; ++i ) {
        tile_begs[i] = aotg.TGO_beg(tg_indices[i]);
        tile_ends[i] = aotg.TGO_end(tg_indices[i]);
    }
    if ( tile_key.swap_pq ) {
        std::swap(tile_begs[0], tile_begs[1]);
        std::swap(tile_ends[0], tile_ends[1]);
    }
    if ( tile_key.swap_rs ) {
        std::swap(tile_begs[2], tile_begs[3]);
        std::swap(tile_ends[2], tile_ends[3]);
    }
    if ( tile_key.swap_pqrs ) {
        std::swap(tile_begs[0], tile_begs[2]);
        std::swap(tile_ends[0], tile_ends[2]);
        std::swap(tile_begs[1], tile_begs[3]);
        std::swap(tile_ends[1], tile_ends[3]);
    }

    // allocate the tile (it will be zero-initialized)
    auto tile_shr_ptr = std::make_shared<sgchol::SparseTileERI>(tile_begs[0], tile_ends[0], tile_begs[1], tile_ends[1], tile_begs[2], tile_ends[2], tile_begs[3], tile_ends[3]);
    sgchol::SparseTileERI & tile = *tile_shr_ptr;

    // if a work vector was not provided, use a temporary one
    std::unique_ptr<std::vector<double> > temp_storage_ptr;
    if ( ! wptr ) {
        temp_storage_ptr = std::make_unique<std::vector<double> >();
        wptr = temp_storage_ptr.get();
    }

    // figure out which shells contribute to each of the four tile dimensions, and get their TGO AO starts and stops
    std::array<std::vector<std::pair<size_t,size_t> >, 4> tile_shells;   // shell indices in each tile dimension (first = TGO, second = OO)
    std::array<std::vector<size_t>, 4> tile_shell_ss; // TGO AO starts and stops of shells in each tile dimension
    // Note: we don't do starts and stops in OO because a tile's shells need not be contiguous in the original ordering.  Also, we don't need them.
    for (size_t i = 0; i < 4; ++i) {
        size_t last_shell = 2 * m_nao + 1; // a shell index that is impossible
        size_t last_shell_OO_beg = m_nao + 5; // impossible AO index
        size_t last_shell_TGO_beg = m_nao + 5; // impossible AO index
        size_t last_shell_size = m_nao + 5; // impossible shell size
        for (size_t p = tile_begs[i]; p < tile_ends[i]; ++p) { // p is the AO index in TGO
            const size_t pOO = m_aotg_ptr->ao_in_OO_from_ao_in_TGO(p); // AO index in OO
            const size_t s = m_TGO_ao_to_shell.at(p); // shell index in TGO
            const size_t sOO = m_OO_ao_to_shell.at(pOO); // shell index in OO
            if ( s != last_shell ) {
                tile_shells[i].push_back( std::make_pair(s, sOO) );
                tile_shell_ss[i].push_back(p);
                last_shell = s;
                last_shell_OO_beg = pOO;
                last_shell_TGO_beg = p;
                last_shell_size = m_TGO_shell_ss.at(s+1) - m_TGO_shell_ss.at(s);
            }
        }
        tile_shell_ss[i].push_back( last_shell_TGO_beg + last_shell_size ); // stopping index for the last shell
        if ( tile_shell_ss[i].back() != tile_ends[i] ) {
            std::cerr << "Warning in ERIVault::get_tile: mismatch in tile's last shell end when i = " << i << std::endl;
            throw std::runtime_error("ERIVault::get_tile: mismatch in tile's last shell end");
        }
        if ( tile_shells[i].size() + 1 != tile_shell_ss[i].size() ) {
            std::cerr << "Error in ERIVault::get_tile: mismatch in number of shells and shell starts/stops in tile dimension " << i << std::endl;
            throw std::runtime_error("ERIVault::get_tile: mismatch in number of shells and shell starts/stops");
        }
        if ( tile_shells[i].size() < 1 ) {
            std::cerr << "Error in ERIVault::get_tile: no shells found in tile dimension " << i << std::endl;
            throw std::runtime_error("ERIVault::get_tile: no shells found in one of the tile dimensions");
        }
    }

    // In the logic below that seeks to avoid computing integrals that we can get via permutational symmetry,
    // we assume that (PQ|QP) is not a possible pattern after the symmetry-based swapping performed on
    // tile_begs and tile_ends above.  We check for this here and throw an error if we see it.
    if ( tile_begs[0] == tile_begs[3] && tile_begs[1] == tile_begs[2] && tile_begs[0] != tile_begs[1] ) {
        #pragma omp critical
        {
            std::cerr << "Error in ERIVault::get_tile: the (" << pt << "," << qt << "|" << rt << "," << st
                      << ") tile led to the (PQ|QP) pattern after symmetry-based swapping."
                      << "\nThis situation was assumed to be impossible." << std::endl;
            throw std::runtime_error("ERIVault::get_tile: saw the (PQ|QP) pattern after symmetry-based swapping");
        }
    }

    // set whether to avoid computing integrals that can be gotten via permutational symmetry
    const bool use_perm_sym = true;

    // one shell quartet at a time, compute the integrals and place them in their correct locations in the tile
    for (size_t s3i = 0; s3i < tile_shells[3].size(); ++s3i) {
    for (size_t s2i = 0; s2i < tile_shells[2].size(); ++s2i) {
    for (size_t s1i = 0; s1i < tile_shells[1].size(); ++s1i) {
    for (size_t s0i = 0; s0i < tile_shells[0].size(); ++s0i) {

        //// skip shells that are zero by symmetry (hack for now)
        //if ( tile_shells[0][s0i].second < 6 &&
        //     tile_shells[1][s1i].second < 6 &&
        //     tile_shells[2][s2i].second < 6 &&
        //     tile_shells[3][s3i].second < 6 ) {
        //    const std::pair<size_t,size_t> pqx = std::minmax(tile_shells[0][s0i].second, tile_shells[1][s1i].second);
        //    const std::pair<size_t,size_t> rsx = std::minmax(tile_shells[2][s2i].second, tile_shells[3][s3i].second);
        //    const auto [pq, rs] = std::minmax(pqx, rsx);
        //    // three s and one p or d orbital on the same atom
        //    if ( pq.second < 3 && rs.first < 3 && 2 < rs.second && rs.second < 6 ) continue;
        //    // two s, one p, and one d on the same atom
        //    if ( pq.second < 3 && 2 < rs.first && rs.first < 5 && rs.second == 5 ) continue;
        //    if ( pq.first < 3 && rs.first < 3 ) {
        //        if ( pq.second == 5 && 2 < rs.second && rs.second < 5 ) continue;
        //        if ( rs.second == 5 && 2 < pq.second && pq.second < 5 ) continue;
        //    }
        //}

        // don't waste time re-computing integrals that we can get via the 8-fold permutational symmetry of the shells
        if (use_perm_sym) {
            if ( tile_begs[0] == tile_begs[1] && tile_begs[0] == tile_begs[2] && tile_begs[0] == tile_begs[3] ) { // 8-fold symmetry, (PP|PP)
                // Will only compute the cases where all three of the following are true:
                //      shell 0 >= shell 1
                //      shell 2 >= shell 3
                //      shell pair (0,1) >= shell pair (2,3)
                if ( tile_shells[0][s0i].first < tile_shells[1][s1i].first ) continue;
                if ( tile_shells[2][s2i].first < tile_shells[3][s3i].first ) continue;
                const std::pair<size_t,size_t> sp01(tile_shells[0][s0i].first, tile_shells[1][s1i].first);
                const std::pair<size_t,size_t> sp23(tile_shells[2][s2i].first, tile_shells[3][s3i].first);
                if ( sp01 < sp23 ) continue;
            } else if ( tile_begs[0] == tile_begs[1] && tile_begs[2] == tile_begs[3] ) { // 4-fold symmetry, (PP|QQ)
                // Will only compute the cases where both of the following are true:
                //      shell 0 >= shell 1
                //      shell 2 >= shell 3
                if ( tile_shells[0][s0i].first < tile_shells[1][s1i].first ) continue;
                if ( tile_shells[2][s2i].first < tile_shells[3][s3i].first ) continue;
            } else if ( tile_begs[0] == tile_begs[2] && tile_begs[1] == tile_begs[3] ) { // 2-fold symmetry, (PQ|PQ)
                // Will only compute the cases where shell pair (0,1) >= shell pair (2,3)
                const std::pair<size_t,size_t> sp01(tile_shells[0][s0i].first, tile_shells[1][s1i].first);
                const std::pair<size_t,size_t> sp23(tile_shells[2][s2i].first, tile_shells[3][s3i].first);
                if ( sp01 < sp23 ) continue;
            } else if ( tile_begs[0] == tile_begs[1] ) { // 2-fold symmetry, (PP|QR)
                // Will only compute the cases where shell 0 >= shell 1
                if ( tile_shells[0][s0i].first < tile_shells[1][s1i].first ) continue;
            } else if ( tile_begs[2] == tile_begs[3] ) { // 2-fold symmetry, (PQ|RR)
                // Will only compute the cases where shell 2 >= shell 3
                if ( tile_shells[2][s2i].first < tile_shells[3][s3i].first ) continue;
            }
        }

        // we fill the block based on the shells in the original ordering, which were placed second in the pairs stored in tile_shells
        m_engine_ptr->fill_block(tile_shells[0][s0i].second, tile_shells[1][s1i].second, tile_shells[2][s2i].second, tile_shells[3][s3i].second, *wptr);

        // now we extract the integrals from wptr and place them in their correct locations in the tile
        const size_t nn0 = tile_shell_ss[0][s0i+1] - tile_shell_ss[0][s0i];
        const size_t nn1 = tile_shell_ss[1][s1i+1] - tile_shell_ss[1][s1i];
        const size_t nn2 = tile_shell_ss[2][s2i+1] - tile_shell_ss[2][s2i];
        const size_t nn3 = tile_shell_ss[3][s3i+1] - tile_shell_ss[3][s3i];
        if (careful) {
            for ( size_t p3 = tile_shell_ss[3][s3i]; p3 < tile_shell_ss[3][s3i+1]; ++p3 ) { // TGO AO index
            for ( size_t p2 = tile_shell_ss[2][s2i]; p2 < tile_shell_ss[2][s2i+1]; ++p2 ) { // TGO AO index
            for ( size_t p1 = tile_shell_ss[1][s1i]; p1 < tile_shell_ss[1][s1i+1]; ++p1 ) { // TGO AO index
            for ( size_t p0 = tile_shell_ss[0][s0i]; p0 < tile_shell_ss[0][s0i+1]; ++p0 ) { // TGO AO index
                const size_t p0s = p0 - tile_shell_ss[0][s0i]; // index of the AO within the shell
                const size_t p1s = p1 - tile_shell_ss[1][s1i]; // index of the AO within the shell
                const size_t p2s = p2 - tile_shell_ss[2][s2i]; // index of the AO within the shell
                const size_t p3s = p3 - tile_shell_ss[3][s3i]; // index of the AO within the shell
                const size_t cc = p0s + nn0 * (p1s + nn1 * (p2s + nn2 * p3s));
                const double x = wptr->at(cc); // integral value
                const size_t p0t = p0 - tile.beg(0); // index of the AO within the tile
                const size_t p1t = p1 - tile.beg(1); // index of the AO within the tile
                const size_t p2t = p2 - tile.beg(2); // index of the AO within the tile
                const size_t p3t = p3 - tile.beg(3); // index of the AO within the tile
                tile.at(p0t, p1t, p2t, p3t) = x; // place the integral in the tile
            } } } }
        } else {
            const double * const wptr_data = wptr->data();
            const size_t tile_beg0 = tile.beg(0);
            const size_t tile_beg1 = tile.beg(1);
            const size_t tile_beg2 = tile.beg(2);
            const size_t tile_beg3 = tile.beg(3);
            for ( size_t p3 = tile_shell_ss[3][s3i]; p3 < tile_shell_ss[3][s3i+1]; ++p3 ) { // TGO AO index
            for ( size_t p2 = tile_shell_ss[2][s2i]; p2 < tile_shell_ss[2][s2i+1]; ++p2 ) { // TGO AO index
            for ( size_t p1 = tile_shell_ss[1][s1i]; p1 < tile_shell_ss[1][s1i+1]; ++p1 ) { // TGO AO index
            for ( size_t p0 = tile_shell_ss[0][s0i]; p0 < tile_shell_ss[0][s0i+1]; ++p0 ) { // TGO AO index
                const size_t p0s = p0 - tile_shell_ss[0][s0i]; // index of the AO within the shell
                const size_t p1s = p1 - tile_shell_ss[1][s1i]; // index of the AO within the shell
                const size_t p2s = p2 - tile_shell_ss[2][s2i]; // index of the AO within the shell
                const size_t p3s = p3 - tile_shell_ss[3][s3i]; // index of the AO within the shell
                const size_t cc = p0s + nn0 * (p1s + nn1 * (p2s + nn2 * p3s));
                const double x = wptr_data[cc]; // integral value
                const size_t p0t = p0 - tile_beg0; // index of the AO within the tile
                const size_t p1t = p1 - tile_beg1; // index of the AO within the tile
                const size_t p2t = p2 - tile_beg2; // index of the AO within the tile
                const size_t p3t = p3 - tile_beg3; // index of the AO within the tile
                tile(p0t, p1t, p2t, p3t) = x; // place the integral in the tile
            } } } }
        }

    } } } }

    // use the permutation symmetry to fill in any skipped pieces
    if (use_perm_sym) {
        const size_t tile_len0 = tile.len(0);
        const size_t tile_len1 = tile.len(1);
        const size_t tile_len2 = tile.len(2);
        const size_t tile_len3 = tile.len(3);
        if ( tile_begs[0] == tile_begs[1] && tile_begs[0] == tile_begs[2] && tile_begs[0] == tile_begs[3] ) { // 8-fold symmetry, (PP|PP)
            // We only computed the cases where all three of the following were true:
            //      shell 0 >= shell 1
            //      shell 2 >= shell 3
            //      shell pair (0,1) >= shell pair (2,3)
            if (tile_len0 != tile_len1 || tile_len0 != tile_len2 || tile_len0 != tile_len3) {
                std::cerr << "Error in ERIVault::get_tile: expected a square first four dimensions for (PP|PP) case" << std::endl;
                throw std::runtime_error("ERIVault::get_tile: expected a square first four dimensions for (PP|PP) case");
            }
            if (careful) {
                for (size_t s3i = 0; s3i < tile_shells[3].size(); ++s3i) {
                for (size_t s2i = 0; s2i < tile_shells[2].size(); ++s2i) {
                for (size_t s1i = 0; s1i < tile_shells[1].size(); ++s1i) {
                for (size_t s0i = 0; s0i < tile_shells[0].size(); ++s0i) {
                    if ( tile_shells[0][s0i].first < tile_shells[1][s1i].first ) continue;
                    if ( tile_shells[2][s2i].first < tile_shells[3][s3i].first ) continue;
                    const std::pair<size_t,size_t> sp01(tile_shells[0][s0i].first, tile_shells[1][s1i].first);
                    const std::pair<size_t,size_t> sp23(tile_shells[2][s2i].first, tile_shells[3][s3i].first);
                    if ( sp01 < sp23 ) continue;
                    for ( size_t p3 = tile_shell_ss[3][s3i]; p3 < tile_shell_ss[3][s3i+1]; ++p3 ) { // TGO AO index
                    for ( size_t p2 = tile_shell_ss[2][s2i]; p2 < tile_shell_ss[2][s2i+1]; ++p2 ) { // TGO AO index
                    for ( size_t p1 = tile_shell_ss[1][s1i]; p1 < tile_shell_ss[1][s1i+1]; ++p1 ) { // TGO AO index
                    for ( size_t p0 = tile_shell_ss[0][s0i]; p0 < tile_shell_ss[0][s0i+1]; ++p0 ) { // TGO AO index
                        const size_t p = p0 - tile_begs[0];
                        const size_t q = p1 - tile_begs[0];
                        const size_t r = p2 - tile_begs[0];
                        const size_t s = p3 - tile_begs[0];
                        const double x = tile.at(p, q, r, s);
                        tile.at(p, q, s, r) = x;
                        tile.at(q, p, r, s) = x;
                        tile.at(q, p, s, r) = x;
                        tile.at(r, s, p, q) = x;
                        tile.at(r, s, q, p) = x;
                        tile.at(s, r, p, q) = x;
                        tile.at(s, r, q, p) = x;
                    } } } }
                } } } }
            } else {
                for (size_t s3i = 0; s3i < tile_shells[3].size(); ++s3i) {
                for (size_t s2i = 0; s2i < tile_shells[2].size(); ++s2i) {
                for (size_t s1i = 0; s1i < tile_shells[1].size(); ++s1i) {
                for (size_t s0i = 0; s0i < tile_shells[0].size(); ++s0i) {
                    if ( tile_shells[0][s0i].first < tile_shells[1][s1i].first ) continue;
                    if ( tile_shells[2][s2i].first < tile_shells[3][s3i].first ) continue;
                    const std::pair<size_t,size_t> sp01(tile_shells[0][s0i].first, tile_shells[1][s1i].first);
                    const std::pair<size_t,size_t> sp23(tile_shells[2][s2i].first, tile_shells[3][s3i].first);
                    if ( sp01 < sp23 ) continue;
                    for ( size_t p3 = tile_shell_ss[3][s3i]; p3 < tile_shell_ss[3][s3i+1]; ++p3 ) { // TGO AO index
                    for ( size_t p2 = tile_shell_ss[2][s2i]; p2 < tile_shell_ss[2][s2i+1]; ++p2 ) { // TGO AO index
                    for ( size_t p1 = tile_shell_ss[1][s1i]; p1 < tile_shell_ss[1][s1i+1]; ++p1 ) { // TGO AO index
                    for ( size_t p0 = tile_shell_ss[0][s0i]; p0 < tile_shell_ss[0][s0i+1]; ++p0 ) { // TGO AO index
                        const size_t p = p0 - tile_begs[0];
                        const size_t q = p1 - tile_begs[0];
                        const size_t r = p2 - tile_begs[0];
                        const size_t s = p3 - tile_begs[0];
                        const double x = tile(p, q, r, s);
                        tile(p, q, s, r) = x;
                        tile(q, p, r, s) = x;
                        tile(q, p, s, r) = x;
                        tile(r, s, p, q) = x;
                        tile(r, s, q, p) = x;
                        tile(s, r, p, q) = x;
                        tile(s, r, q, p) = x;
                    } } } }
                } } } }
            }
        } else if ( tile_begs[0] == tile_begs[1] && tile_begs[2] == tile_begs[3] ) { // 4-fold symmetry, (PP|QQ)
            // We only computed the cases where both of the following were true:
            //      shell 0 >= shell 1
            //      shell 2 >= shell 3
            if (tile_len0 != tile_len1 || tile_len2 != tile_len3) {
                std::cerr << "Error in ERIVault::get_tile: expected square first two and last two dimensions for (PP|QQ) case" << std::endl;
                throw std::runtime_error("ERIVault::get_tile: expected square first two and last two dimensions for (PP|QQ) case");
            }
            if (careful) {
                for ( size_t s = 0; s < tile_len3; s++ ) {
                for ( size_t r = s; r < tile_len2; r++ ) {
                for ( size_t q = 0; q < tile_len1; q++ ) {
                for ( size_t p = q; p < tile_len0; p++ ) {
                    const double x = tile.at(p, q, r, s);
                    tile.at(q, p, r, s) = x;
                    tile.at(p, q, s, r) = x;
                    tile.at(q, p, s, r) = x;
                } } } }
            } else {
                for ( size_t s = 0; s < tile_len3; s++ ) {
                for ( size_t r = s; r < tile_len2; r++ ) {
                for ( size_t q = 0; q < tile_len1; q++ ) {
                for ( size_t p = q; p < tile_len0; p++ ) {
                    const double x = tile(p, q, r, s);
                    tile(q, p, r, s) = x;
                    tile(p, q, s, r) = x;
                    tile(q, p, s, r) = x;
                } } } }
            }
        } else if ( tile_begs[0] == tile_begs[2] && tile_begs[1] == tile_begs[3] ) { // 2-fold symmetry, (PQ|PQ)
            // We only computed the cases where shell pair (0,1) >= shell pair (2,3)
            if (tile_len0 != tile_len2 || tile_len1 != tile_len3) {
                std::cerr << "Error in ERIVault::get_tile: dimensions did not match the way they should for (PQ|PQ) permutation case" << std::endl;
                throw std::runtime_error("ERIVault::get_tile: dimensions did not match the way they should for (PQ|PQ) permutation case");
            }
            if (careful) {
                for (size_t s3i = 0; s3i < tile_shells[3].size(); ++s3i) {
                for (size_t s2i = 0; s2i < tile_shells[2].size(); ++s2i) {
                for (size_t s1i = 0; s1i < tile_shells[1].size(); ++s1i) {
                for (size_t s0i = 0; s0i < tile_shells[0].size(); ++s0i) {
                    const std::pair<size_t,size_t> sp01(tile_shells[0][s0i].first, tile_shells[1][s1i].first);
                    const std::pair<size_t,size_t> sp23(tile_shells[2][s2i].first, tile_shells[3][s3i].first);
                    if ( sp01 < sp23 ) continue;
                    for ( size_t p3 = tile_shell_ss[3][s3i]; p3 < tile_shell_ss[3][s3i+1]; ++p3 ) { // TGO AO index
                    for ( size_t p2 = tile_shell_ss[2][s2i]; p2 < tile_shell_ss[2][s2i+1]; ++p2 ) { // TGO AO index
                    for ( size_t p1 = tile_shell_ss[1][s1i]; p1 < tile_shell_ss[1][s1i+1]; ++p1 ) { // TGO AO index
                    for ( size_t p0 = tile_shell_ss[0][s0i]; p0 < tile_shell_ss[0][s0i+1]; ++p0 ) { // TGO AO index
                        const size_t p = p0 - tile_begs[0];
                        const size_t q = p1 - tile_begs[1];
                        const size_t r = p2 - tile_begs[0];
                        const size_t s = p3 - tile_begs[1];
                        tile.at(r, s, p, q) = tile.at(p, q, r, s);
                    } } } }
                } } } }
            } else {
                for (size_t s3i = 0; s3i < tile_shells[3].size(); ++s3i) {
                for (size_t s2i = 0; s2i < tile_shells[2].size(); ++s2i) {
                for (size_t s1i = 0; s1i < tile_shells[1].size(); ++s1i) {
                for (size_t s0i = 0; s0i < tile_shells[0].size(); ++s0i) {
                    const std::pair<size_t,size_t> sp01(tile_shells[0][s0i].first, tile_shells[1][s1i].first);
                    const std::pair<size_t,size_t> sp23(tile_shells[2][s2i].first, tile_shells[3][s3i].first);
                    if ( sp01 < sp23 ) continue;
                    for ( size_t p3 = tile_shell_ss[3][s3i]; p3 < tile_shell_ss[3][s3i+1]; ++p3 ) { // TGO AO index
                    for ( size_t p2 = tile_shell_ss[2][s2i]; p2 < tile_shell_ss[2][s2i+1]; ++p2 ) { // TGO AO index
                    for ( size_t p1 = tile_shell_ss[1][s1i]; p1 < tile_shell_ss[1][s1i+1]; ++p1 ) { // TGO AO index
                    for ( size_t p0 = tile_shell_ss[0][s0i]; p0 < tile_shell_ss[0][s0i+1]; ++p0 ) { // TGO AO index
                        const size_t p = p0 - tile_begs[0];
                        const size_t q = p1 - tile_begs[1];
                        const size_t r = p2 - tile_begs[0];
                        const size_t s = p3 - tile_begs[1];
                        tile(r, s, p, q) = tile(p, q, r, s);
                    } } } }
                } } } }
            }
        } else if ( tile_begs[0] == tile_begs[1] ) { // 2-fold symmetry, (PP|QR)
            // We only computed the cases where shell 0 >= shell 1.  Now we use these to fill in the cases where shell 0 < shell 1.
            if (tile_len0 != tile_len1) {
                std::cerr << "Error in ERIVault::get_tile: expected a square first two dimensions for (PP|QR) case" << std::endl;
                throw std::runtime_error("ERIVault::get_tile: expected a square first two dimensions for (PP|QR) case");
            }
            if (careful) {
                for ( size_t s = 0; s < tile_len3; s++ )
                for ( size_t r = 0; r < tile_len2; r++ )
                for ( size_t q = 0; q < tile_len1; q++ )
                for ( size_t p = q; p < tile_len0; p++ )
                    tile.at(q, p, r, s) = tile.at(p, q, r, s);
            } else {
                for ( size_t s = 0; s < tile_len3; s++ )
                for ( size_t r = 0; r < tile_len2; r++ )
                for ( size_t q = 0; q < tile_len1; q++ )
                for ( size_t p = q; p < tile_len0; p++ )
                    tile(q, p, r, s) = tile(p, q, r, s);
            }
        } else if ( tile_begs[2] == tile_begs[3] ) { // 2-fold symmetry, (PQ|RR)
            // We only computed the cases where shell 2 >= shell 3
            if (tile_len2 != tile_len3) {
                std::cerr << "Error in ERIVault::get_tile: expected a square last two dimensions for (PQ|RR) case" << std::endl;
                throw std::runtime_error("ERIVault::get_tile: expected a square last two dimensions for (PQ|RR) case");
            }
            if (careful) {
                for ( size_t s = 0; s < tile_len3; s++ )
                for ( size_t r = s; r < tile_len2; r++ )
                for ( size_t q = 0; q < tile_len1; q++ )
                for ( size_t p = 0; p < tile_len0; p++ )
                    tile.at(p, q, s, r) = tile.at(p, q, r, s);
            } else {
                for ( size_t s = 0; s < tile_len3; s++ )
                for ( size_t r = s; r < tile_len2; r++ )
                for ( size_t q = 0; q < tile_len1; q++ )
                for ( size_t p = 0; p < tile_len0; p++ )
                    tile(p, q, s, r) = tile(p, q, r, s);
            }
        }
    }

    // deallocate temporary storage
    temp_storage_ptr.reset();

    // evaluate the "coulomb" and "exchange" 1-norms for the tile
    tile.evaluate_j1norms();
    tile.evaluate_k1norms();
    #pragma omp critical
    {
        std::cout << "HEY, do we even need to be evaluating all these norms?  Perhaps an RMS norm employing ddot would be enough?" << std::endl;
    }

    // If any of these norms is zero, they will all be zero, and we can conclude that the integrals were all
    // screened out by the ERI evaluation engine.  In that case, we save memory by storing an empty tile instead.
    // This signals that the tile can be skipped in many calculations.
    if (tile.jnorm1(0) == 0.0) {
        tile = SparseTileERI();
        #pragma omp critical
        {
            std::cout << "Emptied tile (" << pt << "," << qt << "|" << rt << "," << st << ") tile due to small jnorm1(0)" << std::endl;
        }
    }
    #pragma omp critical
    {
        std::cout << "HEY, don't forget that it may be more efficient to compare the jnorm1(0) to a small threshold rather than to zero exactly!" << std::endl;
    }

    // store the tile in the map
    #pragma omp critical
    {

        // Try to find the tile again, in case another thread placed it in the map while we were computing it
        const auto find_it = m_eri_tile_map.find(tile_key.key);

        // If another thread indeed already placed the tile in the map, then our locking system failed.
        if ( find_it != m_eri_tile_map.end() ) {
            //std::cout << "Warning in ERIVault::get_tile: multiple threads computed the ("
            //          << pt << "," << qt << "|" << rt << "," << st << ") tile" << std::endl;
            //tile_ptr = &find_it->second;
            std::cerr << "Error in ERIVault::get_tile: multiple threads attempted to compute the ("
                      << pt << "," << qt << "|" << rt << "," << st << ") tile" << std::endl;
            throw std::runtime_error("Error in ERIVault::get_tile: multiple threads attempted to compute the same tile");

        // Place the tile in the map and get a pointer to it.
        } else {
            //std::cout << "Storing newly computed (" << pt << "," << qt << "|" << rt << "," << st << ") tile whose size is " << tile_shr_ptr->size() << std::endl;
            auto ret_pair = m_eri_tile_map.insert( std::make_pair(tile_key.key, tile_shr_ptr) );
            //auto iter = ret_pair.first;
            //std::cout << "The size of the stored tile is " << ret_pair.first->second->size() << std::endl;
            const bool inserted = ret_pair.second;
            if ( ! inserted ) {
                std::cerr << "Error in ERIVault::get_tile: failed to insert newly computed tile into the map" << std::endl;
                throw std::runtime_error("Error in ERIVault::get_tile: failed to insert newly computed tile into the map");
            }
            tile_ptr = tile_shr_ptr.get();
            //auto result_pair = m_eri_tile_map.emplace(tile_key.key, tile_shr_ptr);
            //auto iter = result_pair.first; // iterator to the stored tile
            //tile_ptr = iter->second.get(); // set the pointer to the stored tile
        }

    }

    // return a view into the tile that also has info about any symmetry swapping
    this->release_tile_lock(tile_key.key);
    return TileView{tile_key, tile_ptr};

}

/**
 * @brief Releases this thread's lock on a tile.
 * @param key The key of the tile whose lock is to be released.
 */
void sgchol::ERIVault::release_tile_lock(const size_t key) {

    // make sure the lock manager exists
    if ( ! m_lock_manager )  {
        std::cerr << "Error in ERIVault::release_tile_lock: lock manager does not exist" << std::endl;
        throw std::runtime_error("Error in ERIVault::release_tile_lock: lock manager does not exist");
    }

    // get a pointer to the lock that protects the tile locks management data structures
    omp_lock_t * const mngr_lock_ptr = &m_lock_manager->m_tile_locks.back();

    // acquire the lock that protects the locks management data structures
    omp_set_lock(mngr_lock_ptr);

    // get a pointer to the lock that this thread is using
    const int tid = omp_get_thread_num();
    omp_lock_t * lock_ptr = m_lock_manager->m_threads_locks.at(tid);

    // ensure that this thread is using the lock associated with the specified tile key
    const auto it = m_lock_manager->m_locks_in_use.find(key);
    if ( it == m_lock_manager->m_locks_in_use.end() ) {
        std::cerr << "Error in ERIVault::release_tile_lock: no lock is in use for the specified tile key" << std::endl;
        throw std::runtime_error("Error in ERIVault::release_tile_lock: no lock is in use for the specified tile key");
    }
    if ( it->second != lock_ptr ) {
        std::cerr << "Error in ERIVault::release_tile_lock: the lock in use for the specified tile key is not the one used by this thread" << std::endl;
        throw std::runtime_error("Error in ERIVault::release_tile_lock: the lock in use for the specified tile key is not the one used by this thread");
    }

    // remove the entry for this tile key from the map of locks in use
    m_lock_manager->m_locks_in_use.erase(it);

    // release the lock that was in use for this tile key
    omp_unset_lock(lock_ptr);

    // put the released lock back into the vector of free locks
    m_lock_manager->m_free_locks.push_back(lock_ptr);

    // set this thread's lock pointer to nullptr
    m_lock_manager->m_threads_locks.at(tid) = nullptr;

    // release the lock that protects the locks management data structures
    omp_unset_lock(mngr_lock_ptr);

}

/**
 * @brief The calling thread will acquire a lock on the requested tile, blocking if necessary until the tile is free.
 * @param key The key of the tile whose lock is to be acquired.
 */
void sgchol::ERIVault::acquire_tile_lock(const size_t key) {

    // make sure the lock manager exists
    if ( ! m_lock_manager )  {
        std::cerr << "Error in ERIVault::acquire_tile_lock: lock manager does not exist" << std::endl;
        throw std::runtime_error("Error in ERIVault::acquire_tile_lock: lock manager does not exist");
    }

    // get this thread's ID
    const int tid = omp_get_thread_num();

    // make sure this thread is not already using a lock
    if ( m_lock_manager->m_threads_locks.at(tid) != nullptr ) {
        std::cerr << "Error in ERIVault::acquire_tile_lock: thread is already using a lock" << std::endl;
        throw std::runtime_error("Error in ERIVault::acquire_tile_lock: thread is already using a lock");
    }

    // get a pointer to the lock that protects the tile locks management data structures
    omp_lock_t * const mngr_lock_ptr = &m_lock_manager->m_tile_locks.back();

    // keep trying until the lock we are trying to acquire is free
    while (true) {

        // first, acquire the lock that protects the lock management data structures
        omp_set_lock(mngr_lock_ptr);

        //#pragma omp critical
        //{
        //    std::cout << "Thread " << tid << " has acquired the lock manager lock" << std::endl;
        //}

        // check if the tile corresponding to the supplied key is currently locked
        auto it = m_lock_manager->m_locks_in_use.find(key);

        // if it is not locked, lock it and release the lock that protects the lock management data structures
        if ( it == m_lock_manager->m_locks_in_use.end() ) {

            // if no locks are free, we have a problem
            if ( m_lock_manager->m_free_locks.size() == 0 ) {
                std::cerr << "Error in ERIVault::acquire_tile_lock: no free locks available" << std::endl;
                throw std::runtime_error("Error in ERIVault::acquire_tile_lock: no free locks available");
            }

            // take a free lock out of the free locks vector and then lock it
            omp_lock_t * lock_ptr = m_lock_manager->m_free_locks.back();
            m_lock_manager->m_free_locks.pop_back();
            omp_set_lock(lock_ptr);

            // record that this lock is now in use for the specified tile key
            m_lock_manager->m_locks_in_use[key] = lock_ptr;

            // record that this thread is using this lock
            m_lock_manager->m_threads_locks.at(tid) = lock_ptr;

            // all done, so release the lock that protects the lock management data structures and return
            omp_unset_lock(mngr_lock_ptr);
            return;

        // if the tile is already locked, we have to wait for it to be unlocked
        } else {

            // get a pointer to the lock that is in use for the specified tile key
            omp_lock_t * lock_ptr = it->second;

            // release the lock that protects the lock management data structures
            omp_unset_lock(mngr_lock_ptr);

            // Note, it is not safe to operate on the lock management data structures 
            // or the tile data at this point, as it is possible that another thread
            // could acquire the lock management lock and change things before we successfully
            // acquire the lock whose pointer we just got.
            // So, we will wait on the lock, but, when we acquire it, we will immediately
            // release it and start all over again.
            // We will repeat this until the tile in question is free, at which point
            // we will acquire it and return via the other branch of this if-else statement.

            // wait for the lock for the specified tile key to be released, and then acquire it
            omp_set_lock(lock_ptr);

            // release the lock immediately, and then start all over again
            omp_unset_lock(lock_ptr);

        }

    }

}

/**
 * @brief Initialize the locks and related data structures used to manage thread-safe access to tiles in the vault.
 */
void sgchol::ERIVault::init_locks() {
    if ( ! m_lock_manager ) m_lock_manager = std::make_shared<ERIVaultLockManager>();
    m_lock_manager->init_locks();
}

/**
 * @brief Destroy the locks and clear out the related data structures used to manage thread-safe access to tiles in the vault.
 */
void sgchol::ERIVault::destroy_locks() {
    if (m_lock_manager) m_lock_manager->destroy_locks();
}

/**
 * @brief Evaluate all (pq|pq) ERI tiles, which will be stored in the vault for later access.
 * 
 * @param careful Whether to do extra checks when evaluating ERI tiles (e.g. using .at() instead of []).
 */
void sgchol::ERIVault::evaluate_diag_eri_tiles(const bool careful) {

    // get a vector of all p<=q tile group pairs
    const size_t ntg = this->aotg().ntg();
    std::vector<std::pair<size_t,size_t> > pq_tg_pairs;
    for (size_t p = 0; p < ntg; ++p)
        for (size_t q = p; q < ntg; ++q)
            pq_tg_pairs.emplace_back(p, q);

    // get the maximum size of a shell quartet block
    const size_t max_sqb_size = this->get_max_sqb_size();

    std::cout << "About to evaluate the (PQ|PQ) tiles using multiple threads..." << std::endl;

    // have the different threads evaluate different (pq|pq) tiles
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        const auto [start, stop] = sgchol::thread_start_stop(pq_tg_pairs.size(), tid, nthreads);
        std::vector<double> wspace(max_sqb_size, 0.0); // workspace for the thread
        for ( size_t idx = start; idx < stop; ++idx ) {
            const auto [p, q] = pq_tg_pairs.at(idx);
            const auto start_time = std::chrono::high_resolution_clock::now();
            auto tile_view = this->get_tile(p, q, p, q, &wspace, careful);
            //#pragma omp critical
            //{
            //    std::cout << "Thread " << tid << " got its hands on the (" << p << "," << q << "|" << p << "," << q << ") tile." << std::endl;
            //}
            const auto end_time = std::chrono::high_resolution_clock::now();
            const double elapsed = std::chrono::duration<double>(end_time - start_time).count();
            if (p == 0 && q == 0) {
                #pragma omp critical
                {
                    std::cout << "(00|00) tile took " << std::scientific << elapsed << " seconds to compute." << std::endl;
                    const sgchol::SparseTileERI & tile = *(tile_view.p);
                    std::cout << "tile(0,0,0,3) = " << std::scientific << tile.at(0,0,0,3) << std::endl;
                    std::cout << "tile(0,0,0,4) = " << std::scientific << tile.at(0,0,0,4) << std::endl;
                    std::cout << "tile(0,0,0,5) = " << std::scientific << tile.at(0,0,0,5) << std::endl;
                    std::cout << "tile(0,2,1,5) = " << std::scientific << tile.at(0,2,1,5) << std::endl;
                    std::cout << "tile(1,0,5,4) = " << std::scientific << tile.at(1,0,5,4) << std::endl;
                    std::cout << "tile(0,0,3,6) = " << std::scientific << tile.at(0,0,3,6) << std::endl;
                    std::cout << "tile(0,0,3,7) = " << std::scientific << tile.at(0,0,3,7) << std::endl;
                    std::cout << "tile(0,0,3,8) = " << std::scientific << tile.at(0,0,3,8) << std::endl;
                    std::cout << "tile(1,0,3,6) = " << std::scientific << tile.at(1,0,3,6) << std::endl;
                    std::cout << "tile(1,0,3,7) = " << std::scientific << tile.at(1,0,3,7) << std::endl;
                    std::cout << "tile(1,0,3,8) = " << std::scientific << tile.at(1,0,3,8) << std::endl;
                    std::cout << "tile(0,0,7,9) = " << std::scientific << tile.at(0,0,7,9) << std::endl;
                    std::cout << "tile(1,7,0,9) = " << std::scientific << tile.at(1,7,0,9) << std::endl;
                }
            }

        }
    }

}

/**
 * @brief Provides access to a singleton ERIVault object, resetting it if necessary.
 * 
 *   Note that passing empty strings will destroy the current ERIVault object
 *   and replace it with a new default-constructed one.
 * 
 * @param xyz The pyscf-style XYZ coordinates of the molecule in Angstroms.
 * @param basis The basis set to use (e.g. "cc-pvdz").
 * @return A reference to the singleton ERIVault object.
 */
sgchol::ERIVault & sgchol::ERIVault::get_vault(const std::string & xyz, const std::string & basis) {

    // initialize the singleton ERIVault using the default constructor
    static std::unique_ptr<ERIVault> eri_vault_ptr = std::make_unique<ERIVault>();

    // if the strings are empty, destroy the ERIVault and replace it with a new default-constructed one
    if ( xyz.size() == 0 && basis.size() == 0 ) {
        eri_vault_ptr.reset();
        eri_vault_ptr = std::make_unique<ERIVault>();

    // otherwise, reset the ERIVault if necessary
    } else {
        eri_vault_ptr->reset(xyz, basis);
    }

    // return a reference to the singleton ERIVault
    return *eri_vault_ptr;

}

/**
 * @brief Checks whether the tile vew has the provided AO index ranges in TGO after accounting for any symmetry swapping.
 * @param p_beg Beginning AO index in TGO for the 1st index.
 * @param p_end Ending    AO index in TGO for the 1st index.
 * @param q_beg Beginning AO index in TGO for the 2nd index.
 * @param q_end Ending    AO index in TGO for the 2nd index.
 * @param r_beg Beginning AO index in TGO for the 3rd index.
 * @param r_end Ending    AO index in TGO for the 3rd index.
 * @param s_beg Beginning AO index in TGO for the 4th index.
 * @param s_end Ending    AO index in TGO for the 4th index.
 * @return True if we have an ERI tile and it has, after accounting for any symmetry swapping, the provided AO index ranges in TGO.
 */
bool sgchol::ERIVault::TileView::check_begs_ends(const size_t p_beg, const size_t p_end,
                                                 const size_t q_beg, const size_t q_end,
                                                 const size_t r_beg, const size_t r_end,
                                                 const size_t s_beg, const size_t s_end) const {

    ////#pragma omp critical
    ////{
    //    std::cout << "entering ERIVault::TileView::check_begs_ends" << std::endl;
    //    std::cout << "p->beg(0) = " << p->beg(0) << ", p->end(0) = " << p->end(0) << std::endl;
    //    std::cout << "p->beg(1) = " << p->beg(1) << ", p->end(1) = " << p->end(1) << std::endl;
    //    std::cout << "p->beg(2) = " << p->beg(2) << ", p->end(2) = " << p->end(2) << std::endl;
    //    std::cout << "p->beg(3) = " << p->beg(3) << ", p->end(3) = " << p->end(3) << std::endl;
    //    std::cout << "p->size() = " << p->size() << std::endl;
    ////}

    // if we don't have a tile, return false
    if ( ! p ) return false;

    if ( k.swap_pqrs ) {

        if ( k.swap_rs ) {

            if ( k.swap_pq ) {
                // srqp
                return ( p->beg(0) == s_beg && p->end(0) == s_end &&
                         p->beg(1) == r_beg && p->end(1) == r_end &&
                         p->beg(2) == q_beg && p->end(2) == q_end &&
                         p->beg(3) == p_beg && p->end(3) == p_end );
            } else {
                // srpq
                return ( p->beg(0) == s_beg && p->end(0) == s_end &&
                         p->beg(1) == r_beg && p->end(1) == r_end &&
                         p->beg(2) == p_beg && p->end(2) == p_end &&
                         p->beg(3) == q_beg && p->end(3) == q_end );
            }

        } else { // ! k.swap_rs

            if ( k.swap_pq ) {
                // rsqp
                return ( p->beg(0) == r_beg && p->end(0) == r_end &&
                         p->beg(1) == s_beg && p->end(1) == s_end &&
                         p->beg(2) == q_beg && p->end(2) == q_end &&
                         p->beg(3) == p_beg && p->end(3) == p_end );
            } else { // ! k.swap_pq
                // rspq
                return ( p->beg(0) == r_beg && p->end(0) == r_end &&
                         p->beg(1) == s_beg && p->end(1) == s_end &&
                         p->beg(2) == p_beg && p->end(2) == p_end &&
                         p->beg(3) == q_beg && p->end(3) == q_end );
            }

        }

    } else { // ! k.swap_pqrs

        if ( k.swap_rs ) {

            if ( k.swap_pq ) {
                // qpsr
                return ( p->beg(0) == q_beg && p->end(0) == q_end &&
                         p->beg(1) == p_beg && p->end(1) == p_end &&
                         p->beg(2) == s_beg && p->end(2) == s_end &&
                         p->beg(3) == r_beg && p->end(3) == r_end );
            } else { // ! k.swap_pq
                // pqsr
                return ( p->beg(0) == p_beg && p->end(0) == p_end &&
                         p->beg(1) == q_beg && p->end(1) == q_end &&
                         p->beg(2) == s_beg && p->end(2) == s_end &&
                         p->beg(3) == r_beg && p->end(3) == r_end );
            }

        } else { // ! k.swap_rs

            if ( k.swap_pq ) {
                // qprs
                return ( p->beg(0) == q_beg && p->end(0) == q_end &&
                         p->beg(1) == p_beg && p->end(1) == p_end &&
                         p->beg(2) == r_beg && p->end(2) == r_end &&
                         p->beg(3) == s_beg && p->end(3) == s_end );
            } else { // ! k.swap_pq
                // pqrs
                return ( p->beg(0) == p_beg && p->end(0) == p_end &&
                         p->beg(1) == q_beg && p->end(1) == q_end &&
                         p->beg(2) == r_beg && p->end(2) == r_end &&
                         p->beg(3) == s_beg && p->end(3) == s_end );
            }

        }

    }

    std::cerr << "Error in ERIVault::TileView::check_begs_ends: logic error - should not have reached this point" << std::endl;
    throw std::runtime_error("Error in ERIVault::TileView::check_begs_ends: logic error");
    return false;

}