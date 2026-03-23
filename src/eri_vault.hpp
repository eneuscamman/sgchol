/**
 * @file eri_vault.hpp
 * @brief Header for the ERIVault class for managing electron repulsion integrals
 */

#ifndef SGCHOLESKY_ERI_VAULT_HPP
#define SGCHOLESKY_ERI_VAULT_HPP

#include <cstddef>
#include <vector>
#include <map>
#include <string>
#include <memory>
#include <exception>
#include <stdexcept>
#include <iostream>
#include <unordered_map>
#include <utility>

#include "tile_grouper.hpp"
#include "sparse_tile.hpp"
#include "int_engine_base.hpp"
#include "utilities.hpp"

namespace sgchol {

struct ERIVaultLockManager; // forward declaration

class ERIVault {

    public:

        /**
         * @brief Struct for computing ERI tile lookup keys.
         */
        struct TileKey {
            size_t key; //!< the key for looking up this tile's ERIs
            bool swap_pq; //!< whether the p and q indices were swapped when constructing the key
            bool swap_rs; //!< whether the r and s indices were swapped when constructing the key
            bool swap_pqrs; //!< whether pq and rs were swapped when constructing the key
            /**
             * @brief Constructs an ERITileKey object for the given tile group indices.
             * @param ntg The number of tile groups.
             * @param p The 1st tile group index.
             * @param q The 2nd tile group index.
             * @param r The 3rd tile group index.
             * @param s The 4th tile group index.
             */
            TileKey(const size_t ntg, size_t p, size_t q, size_t r, size_t s)
                : swap_pq(false), swap_rs(false), swap_pqrs(false) {
                if ( p > q ) {
                    std::swap(p, q);
                    swap_pq = true;
                }
                size_t pq = sgchol::cmpd_p_le_q_lt_n(p, q, ntg);
                if ( r > s ) {
                    std::swap(r, s);
                    swap_rs = true;
                }
                size_t rs = sgchol::cmpd_p_le_q_lt_n(r, s, ntg);
                if ( pq > rs ) {
                    std::swap(pq, rs);
                    swap_pqrs = true;
                }
                const size_t n_tgp = ( ntg * (ntg + 1) ) / 2; // number of tile group pairs
                if ( pq >= n_tgp || rs >= n_tgp ) {
                    std::cerr << "Error in ERITileKey constructor: pq or rs index too large" << std::endl;
                    throw std::runtime_error("Error in ERITileKey constructor: pq or rs index too large");
                }
                key = pq + n_tgp * rs;
            }
            //bool operator==(const ERITileKey & other) const { return key == other.key; }
            //bool operator!=(const ERITileKey & other) const { return key != other.key; }
            //bool operator< (const ERITileKey & other) const { return key <  other.key; }
            //bool operator> (const ERITileKey & other) const { return key >  other.key; }
            //bool operator<=(const ERITileKey & other) const { return key <= other.key; }
            //bool operator>=(const ERITileKey & other) const { return key >= other.key; }
        };

        /**
         * @brief Struct used for viewing a tile of ERIs.
         */
        struct TileView {
            TileKey k;
            const sgchol::SparseTileERI * p;
            //TileView(TileKey k_in, const SparseTileERI & tile) : k(k_in), p(&t) {}
            bool check_begs_ends(const size_t p_beg, const size_t p_end,
                                 const size_t q_beg, const size_t q_end,
                                 const size_t r_beg, const size_t r_end,
                                 const size_t s_beg, const size_t s_end) const;
        };

        /**
         * @brief Constructs an empty ERIVault object.
         */
        ERIVault() {}

        ~ERIVault();
        void reset(const std::string & xyz, const std::string & basis);
        TileView get_tile(const size_t pt, const size_t qt, const size_t rt, const size_t st, std::vector<double> * wptr = nullptr, const bool careful = false);
        void evaluate_diag_eri_tiles(const bool careful = false);
        static ERIVault & get_vault(const std::string & xyz, const std::string & basis);

        /**
         * @brief Provide access to the AO tile grouper.
         */
        const AOTileGrouper & aotg() const {
            if ( ! m_aotg_ptr ) {
                std::cerr << "Error in ERIVault::aotg(): AO tile grouper not initialized" << std::endl;
                throw std::runtime_error("Error in ERIVault::aotg(): AO tile grouper not initialized");
            }
            return *m_aotg_ptr;
        }

        /**
         * @brief Returns the shell number for the given original-ordering AO index.
         * @param p The AO index in the original ordering.
         * @return The shell index for the AO.
         */
        size_t get_shell_index_OO(const size_t p) const {
            if (p >= m_OO_ao_to_shell.size()) {
                std::cerr << "Error in ERIVault::get_shell_index_OO(): AO index " << p << " out of bounds" << std::endl;
                throw std::runtime_error("Error in ERIVault::get_shell_index_OO(): AO index out of bounds");
            }
            return m_OO_ao_to_shell.at(p);
        }

        /**
         * @brief Returns the shell number for the given tile-group-ordering AO index.
         * @param p The AO index in the tile group ordering.
         * @return The shell index for the AO.
         */
        size_t get_shell_index_TGO(const size_t p) const {
            if (p >= m_TGO_ao_to_shell.size()) {
                std::cerr << "Error in ERIVault::get_shell_index_TGO(): AO index " << p << " out of bounds" << std::endl;
                throw std::runtime_error("Error in ERIVault::get_shell_index_TGO(): AO index out of bounds");
            }
            return m_TGO_ao_to_shell.at(p);
        }

        /**
         * @brief Returns a pointer to the first shell index for the given tile group in TGO.
         * @param t The tile group index.  0 <= t < ntg().
         * @return A pointer to the first shell index for tile group t in the TGO.
         */
        const size_t * tile_shells_beg_TGO(const size_t t) const {
            if (t >= m_TGO_tile_sinfo.size()) {
                std::cerr << "Error in ERIVault::tile_shells_beg_TGO(): tile group index " << t << " out of bounds." << std::endl;
                throw std::runtime_error("Error in ERIVault::tile_shells_beg_TGO(): tile group index out of bounds");
            }
            return m_TGO_tile_shells.data() + m_TGO_tile_sinfo.at(t).first;
        }

        /**
         * @brief Returns a pointer one past the last shell index for the given tile group in TGO.
         * @param t The tile group index.  0 <= t < ntg().
         * @return A pointer one past the last shell index for tile group t in the TGO.
         */
        const size_t * tile_shells_end_TGO(const size_t t) const {
            if (t >= m_TGO_tile_sinfo.size()) {
                std::cerr << "Error in ERIVault::tile_shells_end_TGO(): tile group index " << t << " out of bounds." << std::endl;
                throw std::runtime_error("Error in ERIVault::tile_shells_end_TGO(): tile group index out of bounds");
            }
            const auto & p = m_TGO_tile_sinfo.at(t);
            return m_TGO_tile_shells.data() + p.first + p.second;
        }

        /**
         * @brief Returns the number of shells in the given tile group in TGO.
         * @param t The tile group index.  0 <= t < ntg().
         * @return The number of shells in tile group t in the TGO.
         */
        size_t tile_shell_count_TGO(const size_t t) const {
            if (t >= m_TGO_tile_sinfo.size()) {
                std::cerr << "Error in ERIVault::tile_shells_count_TGO(): tile group index " << t << " out of bounds." << std::endl;
                throw std::runtime_error("Error in ERIVault::tile_shells_count_TGO(): tile group index out of bounds");
            }
            return m_TGO_tile_sinfo.at(t).second;
        }

        /**
         * @brief Returns the first AO index of a shell in the tile group ordering (TGO).
         * @param s The shell index.  0 <= s <= nshell().
         * @return The TGO AO index of the first AO in shell s.  Returns total number of AOs if s == nshell().
         */
        size_t shells_first_ao_TGO(const size_t s) const {
            if (s >= m_TGO_shell_ss.size()) {
                std::cerr << "Error in ERIVault::shells_first_ao_TGO(): shell index " << s << " out of bounds." << std::endl;
                std::cerr << "There are only " << m_nshell << " shells." << std::endl;
                throw std::runtime_error("Error in ERIVault::shells_first_ao_TGO(): shell index out of bounds");
            }
            return m_TGO_shell_ss.at(s);
        }

        /**
         * @brief Returns the number of shells in the system.
         * @return The number of shells.
         */
        size_t nshell() const { return m_nshell; }

        /**
         * @brief Returns the number of atomic orbitals in the system.
         * @return The number of atomic orbitals.
         */
        size_t nao() const { return m_nao; }

        /**
         * @brief Returns the number of AOs in the specified shell.
         * @param s The shell index.
         * @return The number of AOs in shell s.
         */
        size_t nao_in_shell(const size_t s) const {
            if ( ! m_engine_ptr ) {
                std::cerr << "Error in ERIVault::nao_in_shell(): integral engine not initialized" << std::endl;
                throw std::runtime_error("Error in ERIVault::nao_in_shell(): integral engine not initialized");
            }
            if ( s >= m_nshell ) {
                std::cerr << "Error in ERIVault::nao_in_shell(): shell index " << s << " out of bounds" << std::endl;
                throw std::runtime_error("Error in ERIVault::nao_in_shell(): shell index out of bounds");
            }
            return m_engine_ptr->aos_in_shell(s);
        }

        /**
         * @brief Returns a vector of all "unique" shell quartets (pq|rs), in which p<=q, r<=s, and (pq)<=(rs).
         * @return A vector of unique shell quartets.
         */
        std::vector<std::array<size_t,4> > get_unique_shell_quartets() const {
            return m_engine_ptr->get_unique_shell_quartets();
        }

        /**
         * @brief Returns a vector of all "unique" tile group quartets (pq|rs), in which p<=q, r<=s, and (pq)<=(rs).
         * @return A vector of unique tile group quartets.
         */
        std::vector<std::array<size_t,4> > get_unique_tile_quartets() const {
            const size_t ntg = this->aotg().ntg();
            std::vector<std::array<size_t,4> > tg_quartets;
            for (size_t s = 0; s < ntg; s++) {
            for (size_t r = 0; r <= s; r++) {
            for (size_t q = 0; q <= r; q++) {
            for (size_t p = 0; p <= q; p++) {
                const size_t pq = p + q * ntg;
                const size_t rs = r + s * ntg;
                if (pq <= rs) tg_quartets.push_back({p, q, r, s});
            } } } }
            return tg_quartets;
        }

        /**
         * @brief Returns the maximum size of a shell quartet block.
         */
        size_t get_max_sqb_size() const {
            size_t x = 0;
            for ( size_t s = 0; s < m_nshell; ++s )
                x = std::max(x, m_TGO_shell_ss.at(s+1) - m_TGO_shell_ss.at(s));
            x = x * x;
            return x * x;
        }

    private:

        size_t m_nshell; //<! the number of shells

        size_t m_nao; //<! the number of atomic orbitals

        std::vector<std::string> m_elems; //<! the element symbols for each atom

        std::vector<double> m_xyz; //<! the atomic coordinates in Bohr

        std::string m_basis; //<! the basis set being used

        std::unordered_map<size_t, std::shared_ptr<SparseTileERI> > m_eri_tile_map; //<! holds the ERI tiles that have been computed

        std::unique_ptr<sgchol::AOTileGrouper> m_aotg_ptr; //<! keeps track of how AOs are grouped into tiles

        std::shared_ptr<IntEngineBase> m_engine_ptr; //<! the integral engine used to compute ERIs

        std::vector<size_t> m_OO_ao_to_shell; //<! maps each AO index in the original ordering to its shell index

        std::vector<size_t> m_TGO_ao_to_shell; //<! maps each AO index in the tile group ordering to its shell index

        std::vector<size_t> m_TGO_shell_ss; //<! start and stop AO indices for each shell in the tile group ordering

        std::vector<size_t> m_TGO_tile_shells; //<! holds all tiles' lists of shells in the TGO, concatenated

        std::vector<std::pair<size_t,size_t> > m_TGO_tile_sinfo; //<! holds (i,n) for each tile, with i its start in m_TGO_tile_shells and n its number of shells

        std::shared_ptr<ERIVaultLockManager> m_lock_manager; //<! manages locks for thread-safe tile access

        void release_tile_lock(const size_t key);
        void acquire_tile_lock(const size_t key);
        void init_locks();
        void destroy_locks();

};

} // end namespace sgchol

#endif