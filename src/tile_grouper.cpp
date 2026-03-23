#include <iostream>
#include <cstdlib>
#include <string>
#include <exception>
#include <stdexcept>
#include <omp.h>
#include "tile_grouper.hpp"
#include "element_handling.hpp"

namespace sgchol {

/**
 * @brief Constructs an AOTileGrouper object.
 *
 * @param xyz The pyscf-style XYZ atom coordinates in Angstroms.
 * @param basis The AO basis set to use.
 */
AOTileGrouper::AOTileGrouper(const std::string & xyz, const std::string & basis) {

    // define the tile groups by their original ordering (OO) start/stop pairs
    m_ssp_OO = get_ao_tile_groups(xyz, basis);

    // get the tile group ordering (TGO) starts and stops
    size_t k = 0;
    for (size_t m = 0; m < ntg(); m++) {
        m_ss_TGO.push_back(k);
        for ( auto p : m_ssp_OO.at(m) ) {
            k += p.second - p.first;
        }
        if ( m + 1 == m_ssp_OO.size() ) {
            m_ss_TGO.push_back(k);
        }
    }

    // set a value that should be the number of AOs
    const size_t should_be_nao = k;
    
    // set the index flag value
    m_ind_flag = should_be_nao + 10;

    // get the mappings from tile group index pairs to AOs
    m_tgip2ao_OO.resize( ntg() );
    m_tgip2ao_TGO.resize( ntg() );
    k = 0;
    for (size_t m = 0; m < ntg(); m++) {
        for (size_t p = 0; p < m_ssp_OO.at(m).size(); p++) {
            for (size_t i = m_ssp_OO.at(m).at(p).first; i < m_ssp_OO.at(m).at(p).second; i++) {
                m_tgip2ao_OO.at(m).push_back(i);
                m_tgip2ao_TGO.at(m).push_back(k++);
            }
        }
    }

    // ensure that the right number of values were set
    if ( k != should_be_nao || m_ss_TGO.back() != should_be_nao ) {
        std::cerr << "error in AOTileGrouper constructor: mismatch in # of AOs after TGIP->AO maps" << std::endl;
        throw std::runtime_error("error in AOTileGrouper constructor: mismatch in # of AOs after TGIP->AO maps");
    }

    // get the mappings from AOs to tile group index pairs
    m_ao2tgip_OO.assign(  should_be_nao, std::make_pair(m_ind_flag, m_ind_flag) );
    m_ao2tgip_TGO.assign( should_be_nao, std::make_pair(m_ind_flag, m_ind_flag) );
    k = 0;
    for (size_t m = 0; m < ntg(); m++) {
        size_t q = 0;
        for ( auto p : m_ssp_OO.at(m) ) {
            for (size_t i = p.first; i < p.second; i++) {
                auto newpair = std::make_pair(m,q++);
                m_ao2tgip_OO.at(i)    = newpair;
                m_ao2tgip_TGO.at(k++) = newpair;
            }
        }
    }

    // ensure that the right number of values were set
    if ( k != should_be_nao ) {
        std::cerr << "error in AOTileGrouper constructor: mismatch in # of AOs after AO->TGIP maps" << std::endl;
        throw std::runtime_error("error in AOTileGrouper constructor: mismatch in # of AOs after AO->TGIP maps");
    }

    // ensure that the AO->TGIP maps were filled
    for (auto p : m_ao2tgip_OO) {
        if ( p.first == m_ind_flag || p.second == m_ind_flag ) {
            std::cerr << "error in AOTileGrouper constructor: OO AO->TGIP map not filled" << std::endl;
            throw std::runtime_error("error in AOTileGrouper constructor: OO AO->TGIP map not filled");
        }
    }
    for ( auto p : m_ao2tgip_TGO ) {
        if ( p.first == m_ind_flag || p.second == m_ind_flag ) {
            std::cerr << "error in AOTileGrouper constructor: TGO AO->TGIP map not filled" << std::endl;
            throw std::runtime_error("error in AOTileGrouper constructor: TGO AO->TGIP map not filled");
        }
    }

}

/**
 * @brief Arranges MO coefficients into tile group ordering (TGO).
 *
 * @param mocoeff_OO The MO coefficients in the original ordering of the AOs.
 * @param mocoeff_TGO On exit, the MO coefficients in the tile group ordering of the AOs.
 */
void AOTileGrouper::mocoeff_OO_to_TGO(const std::vector<double> & mocoeff_OO, std::vector<double> & mocoeff_TGO) const {
    
    // make sure the input MO coefficient vector's size makes sense
    if ( mocoeff_OO.size() % nao() != 0 ) {
        std::cerr << "error in mocoeff_OO_to_TGO: mocoeff_OO has the wrong size" << std::endl;
        throw std::runtime_error("error in mocoeff_OO_to_TGO: mocoeff_OO has the wrong size");
    }

    // resize the output vector if necessary
    if ( mocoeff_TGO.size() < mocoeff_OO.size() ) {
        mocoeff_TGO.resize( mocoeff_OO.size() );
    }

    // get the number of MOs
    const size_t nmo = mocoeff_OO.size() / nao();

    // get the number of AOs
    const size_t n = nao();

    // arrange the MO coefficients into the TGO ordering
    #pragma omp parallel for
    for (size_t i = 0; i < nmo; i++) {
        std::pair<size_t,size_t> tgip;
        for (size_t pOO = 0; pOO < n; pOO++) {
            tgip = OO_ao2tgip(pOO);
            const size_t pTGO = TGO_tgip2ao( tgip.first, tgip.second );
            mocoeff_TGO.at( pTGO + i * n ) = mocoeff_OO.at( pOO + i * n );
        }
    }

}

/**
 * @brief Returns the length of the AO tile group with the most AOs in it.
 */
size_t AOTileGrouper::max_AO_tile_len() const {
    size_t max_len = 0;
    for (size_t m = 0; m < ntg(); m++) {
        max_len = std::max(max_len, m_ss_TGO.at(m+1) - m_ss_TGO.at(m));
    }
    return max_len;
}

} // end namespace sgchol
