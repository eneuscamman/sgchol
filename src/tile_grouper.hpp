#ifndef SGCHOLESKY_TILE_GROUPER_HPP
#define SGCHOLESKY_TILE_GROUPER_HPP

#include <vector>
#include <cstdlib>
#include <string>
#include <utility>

namespace sgchol {

/**
 * @class AOTileGrouper
 *
 * @brief A struct to hold info on how the AOs are divided into tile groups.
 *
 * Each grouping of AOs into a tile group consists of one or more ranges of AOs.
 * In the original AO index space, these ranges may not be contiguous.
 * We therefore define two orderings of the AOs:
 *  1. Original ordering (OO): the order that comes from the molecular geometry and basis set.
 *  2. Tile-group ordering (TGO): a re-ordering such that each tile group's AOs are contiguous.
 *
 * Each AO gets placed in one tile group, and so ends up associated with three identifiers:
 *  - its OO AO index (original ordering AO index)
 *  - its TGO AO index (tile-group ordering AO index)
 *  - its tile group index pair (TGIP) {m,i}, which tells its tile group m and position i within that group.
 *
 */
class AOTileGrouper {

    protected:

        /**
         * @brief Start and stop pairs for each tile group.
         *
         *  For each tile group, a vector of start/stop pairs that define the
         *  AO ranges for the tile group in the OO (original ordering).
         *
         */
        std::vector<std::vector<std::pair<size_t,size_t> > > m_ssp_OO;

        /**
         * @brief Starts and stops for the tile groups in the TGO (tile-group ordering).
         *
         * Length is ntg()+1, with the last element being the total number of AOs.
         * The starting index for tile group m is m_ss_TGO[m].
         * The stopping index for tile group m is m_ss_TGO[m+1].
         * Each tile group's AOs cover the range [starting,stopping) in the TGO.
         */
        std::vector<size_t> m_ss_TGO;

        /**
         * @brief a mapping to go from an OO AO index to a tile group index pair (TGIP).
         */
        std::vector<std::pair<size_t,size_t> > m_ao2tgip_OO;

        /**
         * @brief a mapping to go from an TGO AO index to a tile group index pair (TGIP).
         */
        std::vector<std::pair<size_t,size_t> > m_ao2tgip_TGO;

        /**
         * @brief a mapping to go from a tile group index pair (TGIP) to the OO AO index
         */
        std::vector<std::vector<size_t> > m_tgip2ao_OO;

        /**
         * @brief a mapping to go from a tile group index pair (TGIP) to the TGO AO index
         */
        std::vector<std::vector<size_t> > m_tgip2ao_TGO;

        /**
         * @brief a flag value indicating that an index has not been set.
         */
        size_t m_ind_flag;

    public:

        /**
         * @brief Return the TGO AO starting index for the given tile group.
         * @param m the tile group index
         * @return the starting index for the tile group
         */
        size_t TGO_beg(const size_t m) const {
            return m_ss_TGO.at(m);
        }

        /**
         * @brief Return the TGO AO stopping index for the given tile group.
         * @param m the tile group index
         * @return the stopping index for the tile group
         */
        size_t TGO_end(const size_t m) const {
            return m_ss_TGO.at(m+1);
        }

        /**
         * @brief Given an AO index in the original ordering, returns its TGIP.
         */
        std::pair<size_t,size_t> OO_ao2tgip(const size_t p) const {
            return m_ao2tgip_OO.at(p);
        }

        /**
         * @brief Given an AO index in the original ordering, returns its tile group index.
         */
        size_t OO_ao2tile(const size_t p) const {
            return m_ao2tgip_OO.at(p).first;
        }

        /**
         * @brief Given an AO index in the original ordering, returns its position within its tile group.
         */
        size_t OO_ao2tpos(const size_t p) const {
            return m_ao2tgip_OO.at(p).second;
        }

        /**
         * @brief Given an AO index in the tile group ordering, returns its TGIP.
         */
        std::pair<size_t,size_t> TGO_ao2tgip(const size_t p) const {
            return m_ao2tgip_TGO.at(p);
        }

        /**
         * @brief Given an AO index in the tile group ordering, returns its tile group index.
         */
        size_t TGO_ao2tile(const size_t p) const {
            return m_ao2tgip_TGO.at(p).first;
        }

        /**
         * @brief Given an AO index in the tile group ordering, returns its position within its tile group.
         */
        size_t TGO_ao2tpos(const size_t p) const {
            return m_ao2tgip_TGO.at(p).second;
        }

        /**
         * @brief Converts from tile group index pair (TGIP) to the original ordering AO index.
         * @param m the tile group index
         * @param i the position within the tile group
         * @return the AO index in the original ordering
         */
        size_t OO_tgip2ao(const size_t m, const size_t i) const {
            return m_tgip2ao_OO.at(m).at(i);
        }

        /**
         * @brief Converts from tile group index pair (TGIP) to the tile group ordering AO index.
         * @param m the tile group index
         * @param i the position within the tile group
         * @return the AO index in the tile group ordering
         */
        size_t TGO_tgip2ao(const size_t m, const size_t i) const {
            return m_tgip2ao_TGO.at(m).at(i);
        }

        /**
         * @brief Converts from an AO index in the original ordering to the corresponding AO index in the tile group ordering.
         * @param p the AO index in the original ordering
         * @return the AO index in the tile group ordering
         */
        size_t ao_in_TGO_from_ao_in_OO(const size_t p) const {
            const auto [m,i] = OO_ao2tgip(p); // m is the tile group, i is the position within the tile group
            return TGO_tgip2ao(m,i);
        }

        /**
         * @brief Converts from an AO index in the tile group ordering to the corresponding AO index in the original ordering.
         * @param p the AO index in the tile group ordering
         * @return the AO index in the original ordering
         */
        size_t ao_in_OO_from_ao_in_TGO(const size_t p) const {
            const auto [m,i] = TGO_ao2tgip(p); // m is the tile group, i is the position within the tile group
            return OO_tgip2ao(m,i);
        }

        /**
         * @brief Returns the number of atomic orbitals.
         */
        size_t nao() const {
            return m_ao2tgip_OO.size();
        }

        /**
         * @brief Returns the number of tile groups.
         */
        size_t ntg() const {
            return m_ssp_OO.size();
        }

        AOTileGrouper(const std::string & xyz, const std::string & basis);
        void mocoeff_OO_to_TGO(const std::vector<double> & mocoeff_OO, std::vector<double> & mocoeff_TGO) const;
        size_t max_AO_tile_len() const;

};

} // end namespace sgchol

#endif