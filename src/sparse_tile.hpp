/**
 * @file sparse_tile.hpp
 * @brief Header file for sparse tile classes.
 * 
 *   Much of the nitty-gritty numerics within sgchol rely on skipping portions of
 *   matrix multiplications or tensor contractions whose contributions will be small.
 * 
 *   To do this in a way that provides rigorous error control, we largely rely on the
 *   1-norm bounds discussed in the following paper:
 * 
 *     "Systematic sparse matrix error control for linear scaling electronic structure calculations"
 *     Emanuel H. Rubensson and Paweł Sałek
 *     J. Comput. Chem. 26, 1628 (2005) 
 *     https://doi.org/10.1002/jcc.20315
 */

#ifndef SGCHOLESKY_SPARSE_TILE_HPP
#define SGCHOLESKY_SPARSE_TILE_HPP

#include <vector>
#include <memory>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <iostream>

namespace sgchol {

/**
 * @class SparseTile
 *
 * @brief Holds the data for a tile in a sparse matrix.
 */
class SparseTile {

    private:

    /**
     * @brief the tile's row index (e.g. 2 if this is the third tile in its column of tiles)
     */
    size_t m_rowi;

    /**
     * @brief the overall matrix index that starts this tile's rows
     */
    size_t m_rowb;

    /**
     * @brief the overall matrix index that ends this tile's rows
     */
    size_t m_rowe;

    /**
     * @brief the tile's column index (e.g. 2 if this is the third tile in its row of tiles)
     */
    size_t m_coli;

    /**
     * @brief the overall matrix index that starts this tile's columns
     */
    size_t m_colb;

    /**
     * @brief the overall matrix index that ends this tile's columns
     */
    size_t m_cole;
    
    /**
     * @brief the 1-norm of the tile
     */
    double m_norm1;

    /**
     * @brief storage for the tile's data if we allocated it ourselves
     */
    std::shared_ptr<std::vector<double> > m_dv;

    /**
     * @brief pointer to the tile's data
     */
    double * m_dptr;

    public:

    SparseTile();
    SparseTile(size_t rowi, size_t rowb, size_t rowe, size_t coli, size_t colb, size_t cole, double * data = nullptr);
    void evaluate_norm1();
    void check_starts_and_ends() const;
    void fill(const double val);
    double norm1_of_col(size_t col) const;

    virtual ~SparseTile() {
        // virtual destructor just in case we want to subclass this
    }

    bool empty() const {
        if (m_dptr) return false;
        return true;
    }

    double norm1() const {
        return m_norm1;
    }

    double * data() {
        return m_dptr;
    }

    const double * data() const {
        return m_dptr;
    }

    size_t rowb() const {
        return m_rowb;
    }

    size_t rowe() const {
        return m_rowe;
    }

    size_t nrows() const {
        return m_rowe - m_rowb;
    }

    size_t colb() const {
        return m_colb;
    }

    size_t cole() const {
        return m_cole;
    }

    size_t ncols() const {
        return m_cole - m_colb;
    }

    size_t size() const {
        return nrows() * ncols();
    }

    /**
     * @brief return the tile's column index (e.g. 2 if this is the third tile in its row of tiles)
     */
    size_t tci() const {
        return m_coli;
    }

    /**
     * @brief return the tile's row index (e.g. 2 if this is the third tile in its column of tiles)
     */
    size_t tri() const {
        return m_rowi;
    }

};

/**
 * @class SparseTileBase
 *
 * @brief Base class for sparse tiles.
 */
class SparseTileBase {

    protected:

        /**
         * @brief the number of dimensions
         */
        size_t m_ndim;

        /**
         * @brief the number of elements in the tile
         */
        size_t m_size;

        /**
         * @brief storage for the tile's data if we allocated it ourselves
         */
        std::shared_ptr<std::vector<double> > m_dv;

        /**
         * @brief pointer to the tile's data
         */
        double * m_dptr;

    public:

        SparseTileBase(const size_t n, double * data = nullptr);

        size_t size() const {
            return m_size;
        }

        bool empty() const {
            return m_size == 0;
        }

        void dim_check(size_t i) const {
            if ( i >= m_ndim ) {
                std::cerr << "SparseTileBase: dim_check failed. i = " << i << " but ndim = " << m_ndim << std::endl;
                throw std::runtime_error("SparseTileBase: dim_check failed, dimension out of range");
            }
        }

        double * data() {
            return m_dptr;
        }

        const double * data() const {
            return m_dptr;
        }

        size_t ndim() const {
            return m_ndim;
        }

};

/**
 * @class SparseTile2DBase
 *
 * @brief Base class for sparse tiles for 2-index tensors.
 */
class SparseTile2DBase : public SparseTileBase {

    protected:

        /**
         * @brief the lengths of the tile in each dimension
         */
        size_t m_len[2];
        
        /**
         * @brief the 1-norm of the tile along each dimension
         *
         *  The 1-norm along a dimension is the maximum sum of
         *  the absolute values of the elements along that dimension
         *  for each fixed value of the other dimensions.
         *
         *  For example, if the tile is t[i,j], then the 1-norm
         *  along the first dimension is max_{j} sum_i |t[i,j]|.
         */
        double m_nrm1[2];

    public:
    
        SparseTile2DBase(const size_t l0, const size_t l1, double * data = nullptr);
        void evaluate_1norms();
        void fill(const double val);
        double norm1_of_dim0_fixing_dim1(const size_t j) const;

        /**
         * @brief Get the length along the specified dimension.
         * @param i The dimension.
         * @return The length along dimension i.
         */
        size_t len(size_t i) const {
            dim_check(i);
            return m_len[i];
        }

        /**
         * @brief Get the 1-norm along the specified dimension.
         * @param i The dimension.
         * @return The 1-norm along dimension i.
         */
        double norm1(size_t i) const {
            dim_check(i);
            return m_nrm1[i];
        }

        size_t cmpd_index(size_t i0, size_t i1) const {
            return i0 + m_len[0] * i1;
        }

};

/**
 * @class SparseTile3DBase
 *
 * @brief Base class for sparse tiles for 3-index tensors.
 */
class SparseTile3DBase : public SparseTileBase {

    protected:

        /**
         * @brief the lengths of the tile in each dimension
         */
        size_t m_len[3];
        
        /**
         * @brief the 1-norm of the tile along each dimension
         *
         *  The 1-norm along a dimension is the maximum sum of
         *  the absolute values of the elements along that dimension
         *  for each fixed value of the other dimensions.
         *
         *  For example, if the tile is t[i,j,k], then the 1-norm
         *  along the middle dimension is max_{i,k} sum_j |t[i,j,k]|.
         */
        double m_nrm1[3];

        double do_1norm_sum(const size_t p0, const size_t p1, const size_t p2) const;

    public:

        SparseTile3DBase(const size_t l0, const size_t l1, const size_t l2, double * data = nullptr);
        void evaluate_1norms();
        double norm1_of_dim1_fixing_dim2(const size_t j) const;
        void fill(const double val);

        /**
         * @brief Get the length along the specified dimension.
         * @param i The dimension.
         * @return The length along dimension i.
         */
        size_t len(size_t i) const {
            dim_check(i);
            return m_len[i];
        }

        /**
         * @brief Get the 1-norm along the specified dimension.
         * @param i The dimension.
         * @return The 1-norm along dimension i.
         */
        double norm1(size_t i) const {
            dim_check(i);
            return m_nrm1[i];
        }

        size_t cmpd_index(size_t i0, size_t i1, size_t i2) const {
            return i0 + m_len[0] * (i1 + m_len[1] * i2);
        }

        double & operator()(size_t i0, size_t i1, size_t i2) {
            return m_dptr[cmpd_index(i0, i1, i2)];
        }

        const double & operator()(size_t i0, size_t i1, size_t i2) const {
            return m_dptr[cmpd_index(i0, i1, i2)];
        }

        double & at(size_t i0, size_t i1, size_t i2) {
            if ( i0 >= m_len[0] || i1 >= m_len[1] || i2 >= m_len[2] )
                throw std::runtime_error("SparseTile3DBase: at(i0,i1,i2) failed, index out of range");
            return m_dptr[cmpd_index(i0, i1, i2)];
        }

        const double & at(size_t i0, size_t i1, size_t i2) const {
            if ( i0 >= m_len[0] || i1 >= m_len[1] || i2 >= m_len[2] )
                throw std::runtime_error("SparseTile3DBase: at(i0,i1,i2) failed, index out of range");
            return m_dptr[cmpd_index(i0, i1, i2)];
        }

};

/**
 * @class SparseTile4DBase
 *
 * @brief Base class for sparse tiles for 4-index tensors.
 */
class SparseTile4DBase : public SparseTileBase {

    protected:

        /**
         * @brief the lengths of the tile in each dimension
         */
        size_t m_len[4];

        ///**
        // * @brief the 1-norm of the tile along each dimension
        // *
        // *  The 1-norm along a dimension is the maximum sum of
        // *  the absolute values of the elements along that dimension
        // *  for each fixed value of the other dimensions.
        // *
        // *  For example, if the tile is t[i,j,k], then the 1-norm
        // *  along the middle dimension is max_{i,k} sum_j |t[i,j,k]|.
        // */
        //double m_nrm1[4];

        //double do_1norm_sum(const size_t p0, const size_t p1, const size_t p2) const;

    public:

        SparseTile4DBase(const size_t l0, const size_t l1, const size_t l2, const size_t l3, double * data = nullptr);
        //void evaluate_1norms();
        //double norm1_of_dim1_fixing_dim2(const size_t j) const;
        void fill(const double val);

        /**
         * @brief Get the length along the specified dimension.
         * @param i The dimension.
         * @return The length along dimension i.
         */
        size_t len(size_t i) const {
            dim_check(i);
            return m_len[i];
        }

        ///**
        // * @brief Get the 1-norm along the specified dimension.
        // * @param i The dimension.
        // * @return The 1-norm along dimension i.
        // */
        //double norm1(size_t i) const {
        //    dim_check(i);
        //    return m_nrm1[i];
        //}

        size_t cmpd_index(size_t i0, size_t i1, size_t i2, size_t i3) const {
            return i0 + m_len[0] * (i1 + m_len[1] * (i2 + m_len[2] * i3));
        }

        double & operator()(size_t i0, size_t i1, size_t i2, size_t i3) {
            return m_dptr[cmpd_index(i0, i1, i2, i3)];
        }

        const double & operator()(size_t i0, size_t i1, size_t i2, size_t i3) const {
            return m_dptr[cmpd_index(i0, i1, i2, i3)];
        }

        double & at(size_t i0, size_t i1, size_t i2, size_t i3) {
            if ( i0 >= m_len[0] || i1 >= m_len[1] || i2 >= m_len[2] || i3 >= m_len[3] )
                throw std::runtime_error("SparseTile4DBase: at(i0,i1,i2,i3) failed, index out of range");
            return m_dptr[cmpd_index(i0, i1, i2, i3)];
        }

        const double & at(size_t i0, size_t i1, size_t i2, size_t i3) const {
            if ( i0 >= m_len[0] || i1 >= m_len[1] || i2 >= m_len[2] || i3 >= m_len[3] )
                throw std::runtime_error("SparseTile4DBase: at(i0,i1,i2,i3) failed, index out of range");
            return m_dptr[cmpd_index(i0, i1, i2, i3)];
        }

};

/**
 * @class SparseTile2DCC
 *
 * @brief Holds the data for a tile in a sparse 2-index tensor in which all indices are contiguous.
 */
class SparseTile2DCC : public SparseTile2DBase {

    protected:

        /**
         * @brief the beginning indices for the tile in each dimension
         */
        size_t m_beg[2];

        /**
         * @brief the ending indices for the tile in each dimension
         */
        size_t m_end[2];

    public:

        SparseTile2DCC();
        SparseTile2DCC(size_t beg0, size_t end0, size_t beg1, size_t end1, double * data = nullptr);

        /**
         * @brief Get the beginning index along the specified dimension.
         * @param i The dimension.
         * @return The beginning index along dimension i.
         */
        size_t beg(size_t i) const {
            dim_check(i);
            return m_beg[i];
        }

        /**
         * @brief Get the ending index along the specified dimension.
         * @param i The dimension.
         * @return The ending index along dimension i.
         */
        size_t end(size_t i) const {
            dim_check(i);
            return m_end[i];
        }

};

/**
 * @class SparseTile2DCN
 *
 * @brief Holds the data for a tile in a sparse 2-index tensor in which only the first index is contiguous.
 */
class SparseTile2DCN : public SparseTile2DBase {

    protected:

        /**
         * @brief the beginning index for the contiguous dimension, which is the first dimension
         */
        size_t m_beg;

        /**
         * @brief the ending index for the contiguous dimension, which is the first dimension
         */
        size_t m_end;

        /**
         * @brief the indices for the tile in the non-contiguous dimension, which is the second dimension
         */
        std::vector<size_t> m_2nd_dim_inds;

    public:

        SparseTile2DCN();
        SparseTile2DCN(size_t beg, size_t end, size_t ninds, const std::vector<size_t> & inds, double * data = nullptr);
        //void write_data_into_dense_chunk(bool cm, size_t na, size_t lda, size_t nb, size_t ldb, double * dense_data) const;

        size_t right_index(size_t i) const {
            if (i >= m_2nd_dim_inds.size())
                throw std::runtime_error("SparseTile2DCN: right_index failed, index out of range");
            return m_2nd_dim_inds[i];
        }

        const std::vector<size_t> & right_indices() const {
            return m_2nd_dim_inds;
        }

        size_t beg() const {
            return m_beg;
        }

        size_t end() const {
            return m_end;
        }

};

/**
 * @class SparseTileERI
 *
 * @brief Holds the data for a tile of the 4-index electron repulsion integral tensor in which all indices are contiguous.
 */
class SparseTileERI : public SparseTile4DBase {

    protected:

        /**
         * @brief the beginning indices for the tile in each dimension
         */
        size_t m_beg[4];

        /**
         * @brief the ending indices for the tile in each dimension
         */
        size_t m_end[4];

        /**
         * @brief the 1-norm of the tile along each "coulomb" dimension
         *   "Coulomb" dimension 0 is the compound index of the 1st and 2nd indices: pq in (pq|rs).
         *   "Coulomb" dimension 1 is the compound index of the 3rd and 4th indices: rs in (pq|rs).
         */
        double m_jnrm1[2];

        /**
         * @brief the 1-norm of the tile along each "exchange" dimension
         *   "Exchange" dimension 0 is the compound index of the 1st and 3rd indices: pr in (pq|rs).
         *   "Exchange" dimension 1 is the compound index of the 2nd and 4th indices: qs in (pq|rs).
         */
        double m_knrm1[2];

    public:

        SparseTileERI();
        SparseTileERI(size_t beg0, size_t end0, size_t beg1, size_t end1, size_t beg2, size_t end2, size_t beg3, size_t end3, double * data = nullptr);
        void evaluate_j1norms();
        void evaluate_k1norms();

        /**
         * @brief Get the beginning index along the specified dimension.
         * @param i The dimension.
         * @return The beginning index along dimension i.
         */
        size_t beg(size_t i) const {
            if (i >= 4) {
                std::cerr << "Error: SparseTileERI::beg called with i >= 4" << std::endl;
                throw std::runtime_error("SparseTileERI: beg failed, index out of range");
            }
            return m_beg[i];
        }

        /**
         * @brief Get the ending index along the specified dimension.
         * @param i The dimension.
         * @return The ending index along dimension i.
         */
        size_t end(size_t i) const {
            if (i >= 4) {
                std::cerr << "Error: SparseTileERI::end called with i >= 4" << std::endl;
                throw std::runtime_error("SparseTileERI: end failed, index out of range");
            }
            return m_end[i];
        }

        /**
         * @brief Get the 1-norm along the specified "coulomb" dimension.
         * @param i The dimension.
         * @return The 1-norm along coulomb dimension i.
         */
        double jnorm1(size_t i) const {
            if (i >= 2) {
                std::cerr << "Error: SparseTileERI::jnorm1 called with i >= 2" << std::endl;
                throw std::runtime_error("SparseTileERI: jnorm1 failed, index out of range");
            }
            // return the 1-norm
            return m_jnrm1[i];
        }

        /**
         * @brief Get the 1-norm along the specified "exchange" dimension
         * @param i The dimension.
         * @return The 1-norm along exchange dimension i.
         */
        double knorm1(size_t i) const {
            if (i >= 2) {
                std::cerr << "Error: SparseTileERI::knorm1 called with i >= 2" << std::endl;
                throw std::runtime_error("SparseTileERI: knorm1 failed, index out of range");
            }
            // return the 1-norm
            return m_knrm1[i];
        }

};

/**
 * @class SparseTile3DCCC
 *
 * @brief Holds the data for a tile in a sparse 3-index tensor in which all indices are contiguous.
 */
class SparseTile3DCCC : public SparseTile3DBase {

    protected:

        /**
         * @brief the beginning indices for the tile in each dimension
         */
        size_t m_beg[3];

        /**
         * @brief the ending indices for the tile in each dimension
         */
        size_t m_end[3];

    public:

        SparseTile3DCCC(size_t beg0, size_t end0, size_t beg1, size_t end1, size_t beg2, size_t end2, double * data = nullptr);

        size_t beg(size_t i) const {
            dim_check(i);
            return m_beg[i];
        }

        size_t end(size_t i) const {
            dim_check(i);
            return m_end[i];
        }

};

/**
 * @class SparseTile3DCCN
 *
 * @brief Holds the data for a tile in a sparse 3-index tensor in which only the first two indices are contiguous.
 */
class SparseTile3DCCN : public SparseTile3DBase {

    protected:

        /**
         * @brief flag to say that the auxiliary storage position has not been set
         */
        const static size_t aux_pos_flag;

        /**
         * @brief position of data related to this tile in any auxiliary storage array
         */
        size_t m_aux_pos;

        /**
         * @brief the beginning indices for the tile in the first two dimensions
         */
        size_t m_beg[2];

        /**
         * @brief the ending indices for the tile in the first two dimensions
         */
        size_t m_end[2];

        /**
         * @brief the indices for the tile in the third dimension
         */
        std::vector<size_t> m_3rd_dim_inds;

    public:

        SparseTile3DCCN();
        SparseTile3DCCN(size_t beg0, size_t end0, size_t beg1, size_t end1, size_t ninds, const std::vector<size_t> & inds, double * data = nullptr);
        size_t right_ind_pos(size_t j) const;

        size_t right_index(size_t i) const {
            if (i >= m_3rd_dim_inds.size())
                throw std::runtime_error("SparseTile3DCCN: right_index failed, index out of range");
            return m_3rd_dim_inds[i];
        }

        const std::vector<size_t> & right_indices() const {
            return m_3rd_dim_inds;
        }

        size_t beg(size_t i) const {
            if (i >= 2)
                throw std::runtime_error("SparseTile3DCCN: beg failed, index out of range");
            return m_beg[i];
        }

        size_t end(size_t i) const {
            if (i >= 2)
                throw std::runtime_error("SparseTile3DCCN: beg failed, index out of range");
            return m_end[i];
        }

        void set_aux_pos(const size_t pos) {
            m_aux_pos = pos;
        }

        size_t get_aux_pos() const {
            if (m_aux_pos == aux_pos_flag)
                throw std::runtime_error("SparseTile3DCCN: get_aux_pos failed, position not set");
            return m_aux_pos;
        }

};

} // end namespace sgchol

#endif
