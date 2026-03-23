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
#include "batched_cholesky.hpp"

namespace sgchol {

/**
 * @brief Constructs a TiledCholFacJJxxyy object.
 *
 * @param br The BatchedResult object from the batched cholesky decomposition.
 * @param xyz The geometry in Angstroms in pySCF format.
 * @param basis The basis set.
 * @param Jcsize The size to use for the cholesky factor index chunks.
 */
TiledCholFacJJxxyy::TiledCholFacJJxxyy(const BatchedResult & br, const std::string & xyz, const std::string & basis, const size_t Jcsize)
: TiledCholFacJJBase(br.nfactor, br.tol, Jcsize, xyz, basis)
{

    // Set a flag value that will tell us if elements of certain vectors are uninitialized.
    const size_t col_flag = m_aotg.ntg() + 10;

    // Get a vector of vectors that will hold, for each AO tile group index xx,
    // the list of AO tile group indices yy that may have significant elements.
    std::vector<std::vector<size_t> > yy_tiles_by_xx(m_aotg.ntg());

    // Get a vector of vectors that will hold, for each AO tile group index xx,
    // a map from an AO tile group index yy to that yy's
    // position in the tile storage for that xx.
    std::vector<std::vector<size_t> > yy_map_by_xx(m_aotg.ntg(), std::vector<size_t>(m_aotg.ntg(), col_flag));

    // Determine which tiles might have elements we need to store
    // and set up the vectors that hold info for each row.
    {
        std::vector<short> tile_has_elements(m_aotg.ntg() * m_aotg.ntg(), 0);
        for (size_t z = 0; z < br.pvals->size(); z++) {
            const size_t p = br.pvals->at(z);
            const size_t q = br.qvals->at(z);
            const size_t xx = m_aotg.OO_ao2tile(p);
            const size_t yy = m_aotg.OO_ao2tile(q);
            tile_has_elements.at( xx + yy * m_aotg.ntg() ) = 1;
            tile_has_elements.at( yy + xx * m_aotg.ntg() ) = 1;
        }
        for (size_t xx = 0; xx < m_aotg.ntg(); xx++) {
            std::vector<size_t> & yylist = yy_tiles_by_xx.at(xx);
            std::vector<size_t> & yymap  = yy_map_by_xx.at(xx);
            for (size_t yy = 0; yy < m_aotg.ntg(); yy++) {
                if ( tile_has_elements.at( yy + xx * m_aotg.ntg() ) ) {
                    yylist.push_back(yy);
                }
            }
            for (size_t q = 0; q < yylist.size(); q++) {
              yymap.at(yylist.at(q)) = q;
            }
        }
    }

    // Set up the tiles
    std::cout << std::endl;
    std::cout << "Setting up tiles for the sparse Cholesky factors" << std::endl;
    std::cout << "There are " << m_JJend << " chunks, each of which holds " << m_Jchunksize << " Cholesky factors" << std::endl;
    std::cout << "There are a total of " << m_ncf << " Cholesky factors" << std::endl;
    std::cout << "There are " << m_aotg.ntg() << " AO tile groups" << std::endl;
    std::cout << "There are a total of " << m_aotg.nao() << " atomic orbitals" << std::endl;
    std::cout << std::endl;
    m_tiles.resize(m_JJend);
    for (size_t JJ = 0; JJ < m_JJend; JJ++) {
        m_tiles.at(JJ).resize(m_aotg.ntg());
    }
    size_t next_JJ = 0;
    #pragma omp parallel
    {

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

            // allocate tiles for this cholesky factor index chunk
            for (size_t xx = 0; xx < m_aotg.ntg(); xx++) {
                const size_t Jb = JJ * m_Jchunksize;
                const size_t Je = Jb + m_Jchunksize;
                const size_t xb = m_aotg.TGO_beg(xx);
                const size_t xe = m_aotg.TGO_end(xx);
                for (size_t yy : yy_tiles_by_xx.at(xx)) {
                    const size_t yb = m_aotg.TGO_beg(yy);
                    const size_t ye = m_aotg.TGO_end(yy);
                    m_tiles.at(JJ).at(xx).push_back(SparseTile3DCCC(Jb, Je, xb, xe, yb, ye));
                    //std::cout << "Allocating tile for J = " << Jb << " to " << Je << ", x = " << xb << " to " << xe << ", y = " << yb << " to " << ye << std::endl;
                }
            }

            // loop over cholesky factors in this tile's
            for (size_t J0 = 0; J0 < m_Jchunksize; J0++) {

                const size_t J = JJ * m_Jchunksize + J0;

                // Leave zeros in the padded region of the last chunk of cholesky factors.
                if (J >= m_ncf) {
                    std::cout << "breaking out of J0 loop because J = " << J << " and m_ncf = " << m_ncf << std::endl;
                    break;
                }

                // loop over the significant AO pairs and fill values into the tiles
                for (size_t saopi = 0; saopi < br.nsig_aop; saopi++) {
                    
                    // get the x and y AO indices
                    const size_t x = br.pvals->at(saopi);
                    const size_t y = br.qvals->at(saopi);
                    
                    // get the tile groups that the AO indices are in
                    const size_t xx = m_aotg.OO_ao2tile(x);
                    const size_t yy = m_aotg.OO_ao2tile(y);

                    // get the position of the tile indices in each other's m_tiles[JJ][xx] and m_tiles[JJ][yy] vectors
                    const size_t xx_pos_in_yy = yy_map_by_xx.at(yy).at(xx);
                    const size_t yy_pos_in_xx = yy_map_by_xx.at(xx).at(yy);
                    if ( yy_pos_in_xx == col_flag || xx_pos_in_yy == col_flag ) {
                        std::cerr << "Error: bad yy_pos_in_xx or xx_pos_in_yy in TiledCholFacJJxxyy constructor." << std::endl;
                        throw std::runtime_error("Error: bad yy_pos_in_xx or xx_pos_in_yy in TiledCholFacJJxxyy constructor.");
                    }
                    
                    // get the indices of the x and y AOs within their respective tiles
                    const size_t x0 = m_aotg.OO_ao2tpos(x);
                    const size_t y0 = m_aotg.OO_ao2tpos(y);
                    
                    // get the value we are placing
                    const double val = br.L->at( J * br.nsig_aop + saopi );

                    // place the value as if x is the middle index and y is the last index
                    m_tiles.at(JJ).at(xx).at(yy_pos_in_xx).at(J0, x0, y0) = val;

                    // place the value as if y is the middle index and x is the last index
                    if ( x != y) {
                        //std::cout << "placing off-diag value in tile for J = " << J << ", x = " << x << ", y = " << y << ", and val = " << val << std::endl;
                        //std::cout << "xx = " << xx << ", yy = " << yy << ", xx_pos_in_yy = " << xx_pos_in_yy << ", yy_pos_in_xx = " << yy_pos_in_xx << std::endl;
                        m_tiles.at(JJ).at(yy).at(xx_pos_in_yy).at(J0, y0, x0) = val;
                    }

                } // end loop over significant AO pairs

            } // end loop over J0 and J

            // evaluate the 1-norms of each tile, sort them, and remove below-threshold tiles
            for (size_t xx = 0; xx < m_aotg.ntg(); xx++) {
                
                // get a reference to the Jx tiles
                std::vector<SparseTile3DCCC> & yytiles = m_tiles.at(JJ).at(xx);

                // evaluate the norm1s of each tile along each dimension
                for (auto & tile : yytiles) {
                    tile.evaluate_1norms();
                    //std::cout << "xx 1-norm for tile with J from " << tile.beg(0) << " to " << tile.end(0)
                    //                                << ", x from " << tile.beg(1) << " to " << tile.end(1)
                    //                                << ", y from " << tile.beg(2) << " to " << tile.end(2)
                    //                                << " was " << tile.norm1(1) << std::endl;
                }
                //std::cout << std::endl;

                // Sort the tiles from largest to smallest in terms of their middle-dimension 1-norm.
                // Note: after this sort, yy_tiles_by_xx and yy_map_by_xx
                //       are no longer valid for this JJ and xx.
                std::sort(yytiles.begin(), yytiles.end(), [](const SparseTile3DCCC & a, const SparseTile3DCCC & b) {
                    return a.norm1(1) > b.norm1(1);
                });

                // remove tiles with middle-dimension 1-norms below the threshold
                for (auto it = yytiles.begin(); it != yytiles.end(); it++) {
                    if (it->norm1(1) < m_tol) {
                        //for (auto it2 = it; it2 != yytiles.end(); it2++) {
                        //    //std::cout << "\ndropping below-threshold tile with J from " << it2->beg(0) << " to " << it2->end(0)
                        //    //                                             << ", x from " << it2->beg(1) << " to " << it2->end(1)
                        //    //                                             << ", y from " << it2->beg(2) << " to " << it2->end(2)
                        //    //                                             << ", and xx 1-norm of " << std::scientific << std::setprecision(2)
                        //    //                                             << it2->norm1(1) << std::endl;
                        //    //std::cout << "\ntile elements:" << std::endl;
                        //    //for (size_t i2 = 0; i2 < it2->len(2); i2++) {
                        //    //    for (size_t i1 = 0; i1 < it2->len(1); i1++) {
                        //    //        for (size_t i0 = 0; i0 < it2->len(0); i0++) {
                        //    //            std::cout << "  " << std::setw(6) << i0
                        //    //                      << "  " << std::setw(6) << i1
                        //    //                      << "  " << std::setw(6) << i2
                        //    //                      << "  " << it2->at(i0, i1, i2) << std::endl;
                        //    //        }
                        //    //    }
                        //    //}
                        //}
                        yytiles.erase(it, yytiles.end());
                        break;
                    }
                }

            } // end loop over xx

        } // end loop over JJ

    } // end omp parallel

    // tell how much memory the tile storage is using
    size_t mem = sizeof(m_tiles); // storage used by the outer vector
    long long memOfST = -1;
    for (size_t JJ = 0; JJ < m_JJend; JJ++) {
        mem += sizeof(m_tiles.at(JJ)); // storage used by the middle vector
        for (size_t xx = 0; xx < m_aotg.ntg(); xx++) {
            mem += sizeof(m_tiles.at(JJ).at(xx)); // storage used by the inner vector
            for (const SparseTile3DCCC & t : m_tiles.at(JJ).at(xx)) {
                mem += sizeof(double) * t.size() + sizeof(t); // storage used by the tiles
                if ( memOfST >= 0 && memOfST != sizeof(t) ) {
                    throw std::runtime_error("Error: unexpected variance in sparse tile class memory footprint in TiledCholFacJJxxyy constructor.");
                }
                memOfST = sizeof(t);
            }
        }
    }
    std::cout << "\nTiledCholFacJJxxyy construction complete" << std::endl;
    std::cout << "Tile memory usage for LJxy = " << std::setprecision(1) << double(mem) / 1.0e6 << " MB" << std::endl;

}

} // end namespace sgchol
