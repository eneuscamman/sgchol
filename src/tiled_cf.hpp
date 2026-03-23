#ifndef SGCHOLESKY_TILED_CF_HPP
#define SGCHOLESKY_TILED_CF_HPP

#include <vector>
#include <memory>
#include <cstdlib>
#include <utility>
#include <string>
#include "sparse_tile.hpp"
#include "tile_grouper.hpp"

namespace sgchol {

class BatchedResult;

/**
 * @class TiledCholFacBase
 *
 * @brief Holds data used by various Cholesky-related tiled array classes.
 *
 */
class TiledCholFacBase {

    protected:

        /**
         * @brief the number of cholesky factors
         */
        size_t m_n_cf;

        /**
         * @brief the number of tile groups the AOs are divided into
         */
        size_t m_ntg;

        /**
         * @brief the tolerance used in the cholesky factorization
         */
        size_t m_tol;

        /**
         * @brief Specification of the tile groups.
         *
         *  Each tile group is specified by a vector of pairs of size_t, where each pair represents
         *  the start and stop indices of a range of AOs that is part of that tile group.
         *  Note that a tile group can contain multiple ranges of AOs, for example if it contains
         *  AOs from multiple atoms.
         *
         */
        std::vector<std::vector<std::pair<size_t,size_t> > > m_tg_info;

        /**
         * @brief Starts and stops for the tile groups (in the group-ordered AO index space)
         */
        std::vector<size_t> m_tg_ss;

        /**
         * @brief a mapping to go from an AO index to a tile group and index within that group
         */
        std::vector<std::pair<size_t,size_t> > m_ao2ti;

        /**
         * @brief a mapping to go from a tile group and index within that group to the AO index
         */
        std::vector<std::vector<size_t> > m_ti2ao;

    public:

    TiledCholFacBase() {}

    virtual ~TiledCholFacBase() {
        // virtual destructor just in case we want to subclass this
    }

    size_t nao() const {
        return m_ao2ti.size();
    }

};

/**
 * @class TiledCholFacJxy
 *
 * @brief Holds the Cholesky-factorization of the ERIs in a tiled format.
 *
 *   The AOs are grouped into chunks.
 *   For each cholesky factor J and each AO chunk x, we store the above-threshold
 *   tiles L^{J}_{x,y} in a vector of tiles.
 *
 */
class TiledCholFacJxy : public TiledCholFacBase {

    protected:

        /**
         * @brief the above-threshold tiles of the Cholesky factor array
         *
         *   The tiles of L^{J}_{x,y} corresponding to a specific J and a specific x
         *   are stored in m_tiles[J][x].
         *   m_tiles has length m_n_cf.
         *   Each m_tiles[J] has length m_ntg.
         *   Each m_tiles[J][x] can have variable length depending on which y chunks
         *   are above threshold for a given J and x.
         */
        std::vector<std::vector<std::vector<SparseTile> > > m_tiles;

    public:

    TiledCholFacJxy(const BatchedResult & br, const std::string & xyz, const std::string & basis);

    virtual ~TiledCholFacJxy() {
        // virtual destructor just in case we want to subclass this
    }

    const std::vector<SparseTile> & ytile_view(const size_t J, const size_t x) const {
        return m_tiles.at(J).at(x);
    }

    //size_t n_tiles_in_column(const size_t J, const size_t x) const {
    //    return ytile_view(J, x).size();
    //}

    size_t tile_row_index(const size_t J, const size_t x, const size_t ii) const {
        return m_tiles.at(J).at(x).at(ii).tri();
    }

};

/**
 * @class TiledCholFacJJBase
 *
 * @brief Base class for storing Cholesky-factorization tensors in sparse tiled format.
 */
class TiledCholFacJJBase {

    protected:

        /**
         * @brief the number of cholesky factors
         */
        size_t m_ncf;

        /**
         * @brief the size of a Cholesky factor index chunk
         */
        size_t m_Jchunksize;

        /**
         * @brief the amount of padding needed so that J breaks evenly into chunks
         */
        size_t m_Jpad;

        /**
         * @brief the number of Choelsky factor index chunks
         */
        size_t m_JJend;

        /**
         * @brief the tolerance of the Cholesky factorization
         */
        double m_tol;

        /**
         * @brief an object tracking how AO indices are grouped into tile groups
         */
        AOTileGrouper m_aotg;

    public:

        TiledCholFacJJBase(size_t ncf, double tol, size_t Jcsize, const std::string & xyz, const std::string & basis);

};

/**
 * @class TiledCholFacJJxxyy
 *
 * @brief Holds the Cholesky-factorization of the ERIs in a sparse format using 3D tiles.
 *
 *   The AOs are grouped into tile groups.
 *   The cholesky factor index (CFI) J is broken into chunks.
 *   For each chunk of CFIs JJ and each AO chunk xx, we store the above-threshold
 *   tiles L^{JJ}_{xx,yy} in a vector of tiles.
 *   Within each tile, J is the first (and fastest) index, x is the second index,
 *   and y is the third (and slowest) index.  In other words, the tiles are
 *   indexed via Jxy in column-major order.
 *
 *   Index notation:
 *     - J is a cholesky factor index
 *     - x is an AO index
 *     - y is an AO index
 *     - JJ indexes the chunks of J
 *     - xx indexes AO tile groups
 *     - yy indexes AO tile groups
 *
 */
class TiledCholFacJJxxyy : public TiledCholFacJJBase {

    protected:

        /**
         * @brief the above-threshold tiles of the Cholesky factor array
         *
         *   The tiles L^{JJ}_{xx,yy} corresponding to tile indices JJ and xx
         *   are stored in the vector m_tiles[JJ][xx].
         *   m_tiles has length (m_ncf + m_Jpad) / m_Jchunksize, where m_Jpad
         *   is however much padding is needed to make the division come out evenly.
         *   The padding will be filled with zeros.
         *   Each m_tiles[JJ] has length m_aotg.ntg().
         *   Each m_tiles[JJ][xx] can have variable length depending on which yy
         *   chunks are above threshold for a given JJ and xx.
         */
        std::vector<std::vector<std::vector<SparseTile3DCCC> > > m_tiles;

    public:

        TiledCholFacJJxxyy(const BatchedResult & br, const std::string & xyz, const std::string & basis, const size_t Jcsize = 16);

        const std::vector<SparseTile3DCCC> & yytile_view(const size_t JJ, const size_t xx) const {
            return m_tiles.at(JJ).at(xx);
        }

        size_t nao() const {
            return m_aotg.nao();
        }

};

/**
 * @class TiledCholFacJJxxjj
 *
 * @brief Holds the one-index-transformed Cholesky-factorization of the ERIs in a sparse format using 3D tiles.
 *
 *   The AOs are grouped into tile groups.
 *   The cholesky factor index (CFI) J is broken into chunks.
 *   For each chunk of CFIs JJ and each AO chunk xx, we store the above-threshold
 *   tiles L^{JJ}_{xx,yy} in a vector of tiles.
 *   Within each tile, J is the first (and fastest) index, x is the second index,
 *   and y is the third (and slowest) index.  In other words, the tiles are
 *   indexed via Jxy in column-major order.
 *
 *   Index notation:
 *     - J is a cholesky factor index
 *     - x is an AO index
 *     - j is an MO index
 *     - JJ indexes the chunks of J
 *     - xx indexes AO tile groups
 */
class TiledCholFacJJxxjj : public TiledCholFacJJBase {

    protected:

        /**
         * @brief the number of MOs
         */
        size_t m_nmo;

        /**
         * @brief The above-threshold tiles.
         *
         *   The tiles R^{JJ}_{xx,jj} corresponding to tile indices JJ and xx
         *   are stored in the vector m_tiles[JJ][xx].
         *   m_tiles has length (m_ncf + m_Jpad) / m_Jchunksize, where m_Jpad
         *   is however much padding is needed to make the division come out evenly.
         *   The padding will be filled with zeros.
         *   Each m_tiles[JJ] has length m_aotg.ntg().
         *   Each m_tiles[JJ][xx] can have variable length depending on which
         *   jj chunks are above threshold for a given JJ and xx.
         */
        std::vector<std::vector<SparseTile3DCCN> > m_tiles;

//        /**
//         * @brief For each JJ and xx, the local MO indices j included in the resulting tile
//         */
//        std::vector<std::vector<std::vector<size_t> > > m_jvals;

        /**
         * @brief For each JJ and j, the tile groups xx with above-threshold elements
         */
        std::vector<std::vector<std::vector<size_t> > > m_xx_in_JJj;

        /**
         * @brief array to store information about which j values are associated with xx values and with individual tiles
         */
        std::vector<size_t> m_j_info_array;

    public:

        TiledCholFacJJxxjj(const TiledCholFacJJxxyy & LJxy, std::vector<double> & mocoeff);
        void evaluate_exchange_matrix_K(const size_t n, double * Kmat) const;
        void evaluate_coulomb_matrix_J(const size_t n, const TiledCholFacJJxxyy & LJxy, const std::vector<double> & mocoeffTGO, double * Jmat) const;
        size_t find_mo_pos_in_tile(const size_t j, const size_t JJ, const size_t xx) const;

        size_t nmo() const {
            return m_nmo;
        }

        /**
         * @brief Return a vector with the xx indices for above-threshold tiles for a given JJ and j.
         * @param JJ The index of the desired chunk of the J Choelsky factors.
         * @param j The MO index.
         * @return A reference to vector of xx indices.
         */
        const std::vector<size_t> & xx_for_JJ_and_j(const size_t JJ, const size_t j) const {
            return m_xx_in_JJj.at(JJ).at(j);
        }

        /**
         * @brief Return a reference to the tile holding data for the JJ and xx index chunks.
         * @param JJ The index of the desired chunk of the J Choelsky factors.
         * @param xx The index of the desired chunk of the x AOs.
         * @return A reference to the tile.
         */
        const SparseTile3DCCN & tile_view(const size_t JJ, const size_t xx) const {
            return m_tiles.at(JJ).at(xx);
        }

        /**
         * @brief Return the number of MOs associated with a given tile group.
         * @param xx The index of the tile group.
         * @return The number of associated MOs.
         */
        size_t nmo_related_to_tile_group(const size_t xx) const {
            return m_j_info_array.at(xx+1) - m_j_info_array.at(xx);
        }

        /**
         * @brief Return an iterator to the beginning of the list of MOs associated with a given tile group.
         * @param xx The index of the tile group.
         * @return The iterator to the beginning of the list of associated MOs.
         */
        const size_t * jlist_for_tile_group_beg(const size_t xx) const {
            return m_j_info_array.data() + ( 1 + m_aotg.ntg() + m_j_info_array.at(xx) );
        }

        /**
         * @brief Return an iterator to the end of the list of MOs associated with a given tile group.
         * @param xx The index of the tile group.
         * @return The iterator to the end of the list of associated MOs.
         */
        const size_t * jlist_for_tile_group_end(const size_t xx) const {
            return m_j_info_array.data() + ( 1 + m_aotg.ntg() + m_j_info_array.at(xx+1) );
        }

        /**
         * @brief Return an iterator to the beginning of the list of MO positions for the specified tile.
         * @param JJ The index of the tile's cholesky factor chunk.
         * @param xx The index of the tile's ao tile group.
         * @return The iterator to the beginning of the list of MO positions.
         */
        const size_t * mo_positions_for_tile_beg(const size_t JJ, const size_t xx) const {
            return m_j_info_array.data() + tile_view(JJ, xx).get_aux_pos() + 1;
        }

        /**
         * @brief Return an iterator to the end of the list of MO positions for the specified tile.
         * @param JJ The index of the tile's cholesky factor chunk.
         * @param xx The index of the tile's ao tile group.
         * @return The iterator to the end of the list of MO positions.
         */
        const size_t * mo_positions_for_tile_end(const size_t JJ, const size_t xx) const {
            const size_t aux_pos = tile_view(JJ, xx).get_aux_pos();
            const size_t npos = m_j_info_array.at(aux_pos);
            return m_j_info_array.data() + aux_pos + 1 + npos;
        }

};


/**
 * @class TiledCholFacJJbbjj
 *
 * @brief Holds the one-index-transformed Cholesky-factorization of the ERIs in a sparse format using 3D tiles.
 *
 *   The cholesky factor index (CFI) J is broken into chunks.
 *   For each chunk of CFIs JJ and each value of the MO index j,
 *   we store the above-threshold tiles L^{JJ}_{bb,j} in a vector of 2D tiles.
 *   Within each tile, J is the first (and fastest) index and b is the second (and slowest) index.
 *
 *   Index notation:
 *     - J is a cholesky factor index
 *     - b is an MO index
 *     - j is an MO index
 *     - JJ indexes the chunks of J
 */
class TiledCholFacJJbbjj : public TiledCholFacJJBase {

    protected:

        /**
         * @brief the number of b MOs
         */
        size_t m_bnmo;

        /**
         * @brief the number of j MOs
         */
        size_t m_jnmo;

        /**
         * @brief The above-threshold tiles.
         *
         *   The tiles L^{JJ}_{bb,j} corresponding to tile indices JJ and j
         *   are stored in the vector m_tiles[j][JJ].
         *   m_tiles has length m_jnmo.
         *   m_tiles[j] has length (m_ncf + m_Jpad) / m_Jchunksize, where m_Jpad
         *   is however much padding is needed to make the division come out evenly.
         *   The padding will be filled with zeros.
         *   Each m_tiles[j][JJ] will have variable size depending on which
         *   MO b values give above-threshold contributions for that j and JJ.
         */
        std::vector<std::vector<SparseTile2DCN> > m_tiles;

    public:

        TiledCholFacJJbbjj(const TiledCholFacJJxxjj & LJxj, const std::vector<double> & mocoeff);
        void compute_mo_tei_slice(const TiledCholFacJJbbjj & other, double * tei_slice) const;
        void compute_mo_tei_slice(const TiledCholFacJJxxjj & other, const std::vector<double> & mocoeff_in, double * tei_slice) const;
        //void to_row_major_dense_LJbj(double * LJbj_out) const;
        void print_elements() const;

        size_t nbmo() const {
            return m_bnmo;
        }

        size_t njmo() const {
            return m_jnmo;
        }

};


/**
 * @class TiledCholFacJxj
 *
 * @brief Holds the one-index-transformed Cholesky-factorization of the ERIs in a tiled format.
 *
 *   The AOs are grouped into chunks.
 *   For each cholesky factor J, we hold a vector of tiles containing the
 *   above-threshold parts of R^{J}_{x,j}.
 *
 */
class TiledCholFacJxj : public TiledCholFacBase {

    protected:

        /**
         * @brief the number of MOs
         */
        size_t m_nmo;

        ///**
        // * @brief flag value for indices
        // */
        //size_t m_ind_flag;

        /**
         * @brief the above-threshold tiles of the Cholesky factor array
         */
        std::vector<std::vector<SparseTile> > m_tiles;

        /**
         * @brief For each J and x, the local MO indices j included in the resulting tile
         */
        std::vector<std::vector<std::vector<size_t> > > m_jvals;

        /**
         * @brief For each J and j, the tile groups x with above-threshold elements
         */
        std::vector<std::vector<std::vector<size_t> > > m_x_in_Jj;

    public:

    TiledCholFacJxj(const TiledCholFacJxy & LJxy, const std::vector<double> & mocoeff);
    void evaluate_exchange_matrix_K(const size_t n, double * Kmat) const;

    virtual ~TiledCholFacJxj() {
        // virtual destructor just in case we want to subclass this
    }

    private:

    size_t find_mo_pos_in_tile(const size_t j, const size_t J, const size_t x) const;

};

size_t prepare_LJxy(const std::string & basis, const std::string & xyz, const double tol, const bool use_disk = true);
const TiledCholFacJJxxyy & get_stored_LJxy(const size_t nao = 0);
void free_LJxy();

} // end namespace sgchol

#endif
