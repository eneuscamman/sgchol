#include <iostream>
#include <iomanip>
#include <vector>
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

namespace sgchol {

/**
 * @brief Constructs a TiledCholFacJxy object.
 *
 * @param br The BatchedResult object from the batched cholesky decomposition.
 * @param xyz The geometry in Angstroms in pySCF format.
 * @param basis The basis set.
 */
TiledCholFacJxy::TiledCholFacJxy(const BatchedResult & br, const std::string & xyz, const std::string & basis) {
    
    // Set the number of cholesky factors
    m_n_cf = br.nfactor;

    // Set the tolerance used by the cholesky decomposition
    m_tol = br.tol;

    // get the specification of how AOs are divided into tile groups
    m_tg_info = get_ao_tile_groups(xyz, basis);

    // get the number of tile groups
    m_ntg = m_tg_info.size();

    // prepare the mappings between AOs and tiles
    m_ao2ti = sgchol::get_ao_to_tile_group_map(br.nao, m_tg_info);
    m_ti2ao = sgchol::get_tile_index_to_ao_map(br.nao, m_tg_info);

    // prepare the tile group starts and stops
    m_tg_ss.resize(m_ntg + 1);
    for (size_t i = 0, k = 0; i < m_ntg; i++) {
        m_tg_ss.at(i) = k;
        k += m_ti2ao.at(i).size();
        if (i + 1 == m_ntg && k != br.nao) {
            std::cerr << "Error: the number of AOs in the tile groups does not match the total number of AOs." << std::endl;
            throw std::runtime_error("Error: the number of AOs in the tile groups does not match the total number of AOs.");
        }
    }
    m_tg_ss.at(m_ntg) = br.nao;

    // Set a flag value that will tell us if elements of certain vectors are uninitialized.
    const size_t col_flag = m_ntg + 10;

    // Get a vector of vectors that will hold, for each row,
    // the list of columns that are nonzero for that row.
    std::vector<std::vector<size_t> > col_tiles_by_row(m_ntg);

    // Get a vector of vectors that will hold, for each row,
    // a map from column tile-group index to that column's
    // position in the tile storage for that row.
    std::vector<std::vector<size_t> > col_map_by_row(m_ntg, std::vector<size_t>(m_ntg, col_flag));

    // Get a vector of vectors that will hold, for each row,
    // a mapping from ao index to a column's tile-group index.
    std::vector<std::vector<size_t> > ao2col_for_each_row(m_ntg, std::vector<size_t>(br.nao, col_flag));

    // Determine which tiles might have elements we need to store
    // and set up the vectors that hold info for each row.
    {
        std::vector<short> tile_has_elements(m_ntg*m_ntg, 0);
        for (size_t z = 0; z < br.pvals->size(); z++) {
            const size_t p = br.pvals->at(z);
            const size_t q = br.qvals->at(z);
            const size_t ptile = m_ao2ti.at(p).first;
            const size_t qtile = m_ao2ti.at(q).first;
            tile_has_elements.at( ptile + m_ntg * qtile ) = 1;
            tile_has_elements.at( qtile + m_ntg * ptile ) = 1;
        }
        for (size_t rowtile = 0; rowtile < m_ntg; rowtile++) {
            std::vector<size_t> & clist = col_tiles_by_row.at(rowtile);
            std::vector<size_t> & cmap  = col_map_by_row.at(rowtile);
            std::vector<size_t> & ao2c  = ao2col_for_each_row.at(rowtile);
            for (size_t coltile = 0; coltile < m_ntg; coltile++) {
                if (tile_has_elements.at(coltile + m_ntg * rowtile)) {
                    clist.push_back(coltile);
                    for (size_t p : m_ti2ao.at(coltile)) {
                        ao2c.at(p) = coltile;
                    }
                }
            }
            for (size_t q = 0; q < clist.size(); q++) {
              cmap.at(clist.at(q)) = q;
            }
        }
    }

    // Set up the tiles
    m_tiles.resize(m_n_cf);
    for (size_t J = 0; J < m_n_cf; J++) {
        m_tiles.at(J).resize(m_ntg);
    }
    size_t next_cf = 0;
    #pragma omp parallel
    {

        const int tid = omp_get_thread_num();
        const int nthread = omp_get_num_threads();

        //auto tss = sgchol::thread_start_stop(m_n_cf, tid, nthread);
        //for (size_t J = tss.first; J < tss.second; J++) {
        //}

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

            // allocate tiles for this cholesky factor
            for (size_t x = 0; x < m_ntg; x++) {
                const size_t rb = m_tg_ss.at(x);
                const size_t re = m_tg_ss.at(x+1);
                for (size_t y : col_tiles_by_row.at(x)) {
                    const size_t cb = m_tg_ss.at(y);
                    const size_t ce = m_tg_ss.at(y+1);
                    m_tiles.at(J).at(x).push_back(SparseTile(x, rb, re, y, cb, ce));
                }
            }

            // loop over the significant AO pairs and fill values into the tiles
            for (size_t saopi = 0; saopi < br.nsig_aop; saopi++) {
                
                // get the p and q AO indices
                const size_t p = br.pvals->at(saopi);
                const size_t q = br.qvals->at(saopi);
                
                // get the tile groupings that the AO indices correspond to
                const size_t ptile = m_ao2ti.at(p).first;
                const size_t qtile = m_ao2ti.at(q).first;
                
                // get the indices of the p and q AOs within their respective tiles
                const size_t pidx = m_ao2ti.at(p).second;
                const size_t qidx = m_ao2ti.at(q).second;
                
                // get the value we are placing
                const double val = br.L->at( J * br.nsig_aop + saopi );

                // place the value as if p is a row and q is a column
                if (true) {
                    const size_t qcol = ao2col_for_each_row.at(ptile).at(q);
                    if ( qcol == col_flag ) {
                        std::cerr << "Error: bad qcol in TiledCholFacJxy constructor." << std::endl;
                        throw std::runtime_error("Error: bad qcol in TiledCholFacJxy constructor.");
                    }
                    const size_t qpos = col_map_by_row.at(ptile).at(qcol);
                    if ( qpos == col_flag ) {
                        std::cerr << "Error: bad qpos in TiledCholFacJxy constructor." << std::endl;
                        throw std::runtime_error("Error: bad qpos in TiledCholFacJxy constructor.");
                    }
                    const size_t nrow = m_tiles.at(J).at(ptile).at(qpos).nrows();
                    m_tiles.at(J).at(ptile).at(qpos).data()[ pidx + nrow * qidx] = val;
                }

                // place the value as if q is a row and p is a column
                if (p != q) {
                    const size_t pcol = ao2col_for_each_row.at(qtile).at(p);
                    if ( pcol == col_flag ) {
                        std::cerr << "Error: bad pcol in TiledCholFacJxy constructor." << std::endl;
                        throw std::runtime_error("Error: bad pcol in TiledCholFacJxy constructor.");
                    }
                    const size_t ppos = col_map_by_row.at(qtile).at(pcol);
                    if ( ppos == col_flag ) {
                        std::cerr << "Error: bad ppos in TiledCholFacJxy constructor." << std::endl;
                        throw std::runtime_error("Error: bad ppos in TiledCholFacJxy constructor.");
                    }
                    const size_t nrow = m_tiles.at(J).at(qtile).at(ppos).nrows();
                    m_tiles.at(J).at(qtile).at(ppos).data()[ qidx + nrow * pidx] = val;
                }

            } // end loop over significant AO pairs

            // evaluate the norm1 of each tile, sort them, and remove below-threshold tiles
            for (size_t x = 0; x < m_ntg; x++) {
                
                // get a reference to the Jx tiles
                std::vector<SparseTile> & ytiles = m_tiles.at(J).at(x);

                // evaluate the norm1 of each tile
                for (auto & tile : ytiles) {
                    tile.evaluate_norm1();
                }

                // Sort the tiles from largest to smallest norm1.
                // Note: after this sort, col_tiles_by_row, col_map_by_row, and ao2col_for_each_row
                //       are no longer valid for this J and x.
                std::sort(ytiles.begin(), ytiles.end(), [](const SparseTile & a, const SparseTile & b) {
                    return a.norm1() > b.norm1();
                });
                
                // remove tiles with norm1 below the threshold
                for (auto it = ytiles.begin(); it != ytiles.end(); it++) {
                    if (it->norm1() < m_tol) {
                        ytiles.erase(it, ytiles.end());
                        break;
                    }
                }

            } // end loop over x

        } // end loop over J

    } // end omp parallel

    // tell how much memory the tile storage is using
    size_t mem = 0;
    long long memOfST = -1;
    for (size_t J = 0; J < m_n_cf; J++) {
        for (size_t x = 0; x < m_ntg; x++) {
            for (const SparseTile & t : m_tiles.at(J).at(x)) {
                mem += sizeof(double) * t.size() + sizeof(t);
                if ( memOfST >= 0 && memOfST != sizeof(t) ) {
                    throw std::runtime_error("Error: unexpected variance in SparseTile class memory footprint in TiledCholFacJxy constructor.");
                }
                memOfST = sizeof(t);
            }
        }
    }
    std::cout << "\nTiledCholFacJxy construction complete" << std::endl;
    std::cout << "Tile memory usage for LJxy = " << std::setprecision(1) << double(mem) / 1.0e6 << " MB" << std::endl;
    //std::cout << "SparseTile class memory use = " << memOfST << " bytes" << std::endl;

}

} // end namespace sgchol
