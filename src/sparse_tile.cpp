/**
 * @file sparse_tile.cpp
 * @brief Implementation file for sparse tile classes.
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

#include <iostream>
#include <utility>
#include <stdexcept>
#include <exception>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <limits>
#include "sparse_tile.hpp"

namespace sgchol {

SparseTile::SparseTile() : m_rowi(0), m_rowb(0), m_rowe(0), m_coli(0), m_colb(0), m_cole(0), m_norm1(0.0), m_dptr(nullptr) {
    // default constructor just sets everything to zero
}

SparseTile::SparseTile(size_t rowi, size_t rowb, size_t rowe, size_t coli, size_t colb, size_t cole, double * data) {

    m_rowi = rowi;
    m_rowb = rowb;
    m_rowe = rowe;
    m_coli = coli;
    m_colb = colb;
    m_cole = cole;

    check_starts_and_ends();

    // if we were given a pointer to where to store the data, use it
    if ( data ) {
        m_dptr = data;
        evaluate_norm1();
    
    // otherwise, allocate the memory ourselves
    } else {
        m_dptr = nullptr;
        const size_t n = nrows() * ncols();
        if (n > 0) {
            m_dv.reset( new std::vector<double>(n, 0.0) );
            m_dptr = m_dv->data();
        }
        m_norm1 = 0.0;
    }

}

void SparseTile::check_starts_and_ends() const {
    if (m_rowb > m_rowe) {
        std::cerr << "error in SparseTile: m_rowb must be <= m_rowe" << std::endl;
        throw std::runtime_error("error in SparseTile: m_rowb must be <= m_rowe");
    }
    if (m_colb > m_cole) {
        std::cerr << "error in SparseTile: m_colb must be <= m_cole" << std::endl;
        throw std::runtime_error("error in SparseTile: m_colb must be <= m_cole");
    }
}

double SparseTile::norm1_of_col(size_t col) const {
    if (col < m_colb || col >= m_cole) {
        std::cerr << "error in SparseTile::norm1_of_col: col " << col << " is out of range" << std::endl;
        throw std::runtime_error("error in SparseTile::norm1_of_col: col is out of range");
    }
    const size_t nr = nrows();
    const size_t c = col - m_colb;
    double col_norm1 = 0.0;
    for (size_t i = 0; i < nr; i++) {
        col_norm1 += std::abs( m_dptr[i + nr * c] );
    }
    return col_norm1;
}

void SparseTile::evaluate_norm1() {
    m_norm1 = 0.0;
    for (size_t j = m_colb; j < m_cole; j++) {
        m_norm1 = std::max(m_norm1, norm1_of_col(j));
    }
}

void SparseTile::fill(const double val) {
    const size_t nr = nrows();
    const size_t nc = ncols();
    std::fill(m_dptr, m_dptr + nr * nc, val);
    m_norm1 = std::abs(val) * double(nr);
}

/**
 * @brief Constructs a SparseTileBase object.
 *
 * If data is a null pointer, then the tile will allocate its own memory.
 * Otherwise, the tile will use the data array pointed to by data, which is
 * assumed to be of length n.
 *
 * @param n The number of elements in the tile.
 * @param data A null pointer or a pointer to an existing array of length n.
 */
SparseTileBase::SparseTileBase(const size_t n, double * data)
: m_ndim(0), m_size(n), m_dv(), m_dptr(nullptr)
{
    if ( data ) {
        m_dptr = data;
    } else {
        if (n > 0) {
            m_dv.reset( new std::vector<double>(n, 0.0) );
            m_dptr = m_dv->data();
        }
    }
}

/**
 * @brief Constructs a SparseTile2DBase object.
 *
 * @param l0 The length of the 1st dimension of the tile.
 * @param l1 The length of the 2nd dimension of the tile.
 * @param data A null pointer or a pointer to an existing array of length l0 * l1.
 */
SparseTile2DBase::SparseTile2DBase(const size_t l0, const size_t l1, double * data)
: SparseTileBase(l0 * l1, data)
{
    m_ndim = 2;
    m_len[0] = l0;
    m_len[1] = l1;
    if (m_dv || size() == 0) {
        m_nrm1[0] = 0.0;
        m_nrm1[1] = 0.0;
    } else {
        evaluate_1norms();
    }
}

/**
 * @brief Constructs a SparseTile3DBase object.
 *
 * @param l0 The length of the 1st dimension of the tile.
 * @param l1 The length of the 2nd dimension of the tile.
 * @param l2 The length of the 3rd dimension of the tile.
 * @param data A null pointer or a pointer to an existing array of length l0 * l1 * l2.
 */
SparseTile3DBase::SparseTile3DBase(const size_t l0, const size_t l1, const size_t l2, double * data)
: SparseTileBase(l0 * l1 * l2, data)
{
    m_ndim = 3;
    m_len[0] = l0;
    m_len[1] = l1;
    m_len[2] = l2;
    if (m_dv || size() == 0) {
        m_nrm1[0] = 0.0;
        m_nrm1[1] = 0.0;
        m_nrm1[2] = 0.0;
    } else {
        evaluate_1norms();
    }
}

/**
 * @brief Constructs a SparseTile4DBase object.
 *
 * @param l0 The length of the 1st dimension of the tile.
 * @param l1 The length of the 2nd dimension of the tile.
 * @param l2 The length of the 3rd dimension of the tile.
 * @param l3 The length of the 4th dimension of the tile.
 * @param data A null pointer or a pointer to an existing array of length l0 * l1 * l2 * l3.
 */
SparseTile4DBase::SparseTile4DBase(const size_t l0, const size_t l1, const size_t l2, const size_t l3, double * data)
: SparseTileBase(l0 * l1 * l2 * l3, data)
{
    m_ndim = 4;
    m_len[0] = l0;
    m_len[1] = l1;
    m_len[2] = l2;
    m_len[3] = l3;
    //if (m_dv || size() == 0) {
    //    m_nrm1[0] = 0.0;
    //    m_nrm1[1] = 0.0;
    //    m_nrm1[2] = 0.0;
    //    m_nrm1[3] = 0.0;
    //} else {
    //    evaluate_1norms();
    //}
}

/**
 * @brief Fills the tile with the specified value.
 * @param val The value to fill the tile with.
 */
void SparseTile4DBase::fill(const double val) {
    const size_t n = size();
    std::fill(m_dptr, m_dptr + n, val);
    //for (size_t i = 0; i < 4; i++)
    //    m_nrm1[i] = std::abs(val) * double(m_len[i]);
}

/**
 * @brief Constructs a SparseTile2DCC object.
 *
 * @param beg0 The beginning index of the first dimension.
 * @param end0 The ending index of the first dimension.
 * @param beg1 The beginning index of the second dimension.
 * @param end1 The ending index of the second dimension.
 * @param data A null pointer or a pointer to an existing array of length (end0 - beg0) * (end1 - beg1).
 */
SparseTile2DCC::SparseTile2DCC(size_t beg0, size_t end0, size_t beg1, size_t end1, double * data)
: SparseTile2DBase(end0 - beg0, end1 - beg1, data)
{
    m_beg[0] = beg0;
    m_beg[1] = beg1;
    m_end[0] = end0;
    m_end[1] = end1;
}

/**
 * @brief Default constructor for SparseTile2DCC, which just sets everything to zero.
 */
SparseTile2DCC::SparseTile2DCC() : SparseTile2DBase(0, 0) {
    m_beg[0] = 0;
    m_beg[1] = 0;
    m_end[0] = 0;
    m_end[1] = 0;
}

/**
 * @brief Default constructor for SparseTileERI, which just sets everything to zero.
 */
SparseTileERI::SparseTileERI() : SparseTile4DBase(0, 0, 0, 0) {
    m_beg[0] = 0;
    m_beg[1] = 0;
    m_beg[2] = 0;
    m_beg[3] = 0;
    m_end[0] = 0;
    m_end[1] = 0;
    m_end[2] = 0;
    m_end[3] = 0;
    m_jnrm1[0] = 0.0;
    m_jnrm1[1] = 0.0;
    m_knrm1[0] = 0.0;
    m_knrm1[1] = 0.0;
}

/**
 * @brief Constructor for SparseTileERI.
 * 
 * @param beg0 The beginning index of the 1st dimension.
 * @param end0 The ending    index of the 1st dimension.
 * @param beg1 The beginning index of the 2nd dimension.
 * @param end1 The ending    index of the 2nd dimension.
 * @param beg2 The beginning index of the 3rd dimension.
 * @param end2 The ending    index of the 3rd dimension.
 * @param beg3 The beginning index of the 4th dimension.
 * @param end3 The ending    index of the 4th dimension.
 * @param data A null pointer or a pointer to an existing array of the correct length.
 */
SparseTileERI::SparseTileERI(size_t beg0, size_t end0, size_t beg1, size_t end1,
                             size_t beg2, size_t end2, size_t beg3, size_t end3, double * data)
: SparseTile4DBase(end0-beg0, end1-beg1, end2-beg2, end3-beg3, data)
{
    m_beg[0] = beg0;
    m_beg[1] = beg1;
    m_beg[2] = beg2;
    m_beg[3] = beg3;
    m_end[0] = end0;
    m_end[1] = end1;
    m_end[2] = end2;
    m_end[3] = end3;
    m_jnrm1[0] = 0.0;
    m_jnrm1[1] = 0.0;
    m_knrm1[0] = 0.0;
    m_knrm1[1] = 0.0;
    if (data) {
        evaluate_j1norms();
        evaluate_k1norms();
    }
}

/**
 * @brief Evaluates the "coulomb" 1-norms of the tile.
 * 
 *   These 1-norms are equivalent to first compounding pq and rs in (pq|rs)
 *   so that the tile is effectively a SparseTile2DCC tile indexed by pq and rs
 *   and then evaluating the 1-norms for that 2D matrix tile.
 */
void SparseTileERI::evaluate_j1norms() {

    m_jnrm1[0] = 0.0;
    m_jnrm1[1] = 0.0;

    if (empty()) return;

    const size_t pq_len = m_len[0] * m_len[1];
    const size_t rs_len = m_len[2] * m_len[3];

    for (size_t rs = 0; rs < rs_len; rs++) {
        double x = 0.0;
        for (size_t pq = 0; pq < pq_len; pq++) {
            x += std::abs( m_dptr[pq + pq_len * rs] );
        }
        m_jnrm1[0] = std::max(m_jnrm1[0], x);
    }

    for (size_t pq = 0; pq < pq_len; pq++) {
        double x = 0.0;
        for (size_t rs = 0; rs < rs_len; rs++) {
            x += std::abs( m_dptr[pq + pq_len * rs] );
        }
        m_jnrm1[1] = std::max(m_jnrm1[1], x);
    }

}

/**
 * @brief Evaluates the "exchange" 1-norms of the tile.
 * 
 *   These 1-norms are equivalent to first compounding pr and qs in (pq|rs)
 *   so that the tile is effectively a SparseTile2DCC tile indexed by pr and qs
 *   and then evaluating the 1-norms for that 2D matrix tile.
 */
void SparseTileERI::evaluate_k1norms() {

    m_knrm1[0] = 0.0;
    m_knrm1[1] = 0.0;

    if (empty()) return;

    for (size_t s = 0; s < m_len[3]; s++) {
        size_t qs = m_len[0] * ( 0 + m_len[1] * m_len[2] * s );
        const size_t qs_end = qs + m_len[1] * m_len[0];
        for ( ; qs < qs_end; qs += m_len[0]) {
            double x = 0.0;
            for (size_t r = 0; r < m_len[2]; r++) {
                size_t pr = m_len[0] * m_len[1] * r;
                const size_t pr_end = pr + m_len[0];
                for ( ; pr < pr_end; pr++) {
                    x += std::abs( m_dptr[pr + qs] );
                }
            }
            m_knrm1[0] = std::max(m_knrm1[0], x);
        }
    }

    for (size_t r = 0; r < m_len[2]; r++) {
        size_t pr = m_len[0] * m_len[1] * r;
        const size_t pr_end = pr + m_len[0];
        for ( ; pr < pr_end; pr++) {
            double x = 0.0;
            for (size_t s = 0; s < m_len[3]; s++) {
                size_t qs = m_len[0] * ( 0 + m_len[1] * m_len[2] * s );
                const size_t qs_end = qs + m_len[1] * m_len[0];
                for ( ; qs < qs_end; qs += m_len[0]) {
                    x += std::abs( m_dptr[pr + qs] );
                }
            }
            m_knrm1[1] = std::max(m_knrm1[1], x);
        }
    }

}

/**
 * @brief Constructs a SparseTile3DCCC object.
 *
 * @param beg0 The beginning index of the first dimension.
 * @param end0 The ending index of the first dimension.
 * @param beg1 The beginning index of the second dimension.
 * @param end1 The ending index of the second dimension.
 * @param beg2 The beginning index of the third dimension.
 * @param end2 The ending index of the third dimension.
 * @param data A null pointer or a pointer to an existing array of length (end0 - beg0) * (end1 - beg1) * (end2 - beg2).
 */
SparseTile3DCCC::SparseTile3DCCC(size_t beg0, size_t end0, size_t beg1, size_t end1, size_t beg2, size_t end2, double * data)
: SparseTile3DBase(end0 - beg0, end1 - beg1, end2 - beg2, data)
{
    m_beg[0] = beg0;
    m_beg[1] = beg1;
    m_beg[2] = beg2;
    m_end[0] = end0;
    m_end[1] = end1;
    m_end[2] = end2;
}

const size_t SparseTile3DCCN::aux_pos_flag = std::numeric_limits<size_t>::max();

/**
 * @brief Constructs a SparseTile3DCCN object.
 *
 * @param beg0 The beginning index of the first dimension.
 * @param end0 The ending index of the first dimension.
 * @param beg1 The beginning index of the second dimension.
 * @param end1 The ending index of the second dimension.
 * @param ninds The number of indices for the third dimension.
 * @param inds A vector containing the indices for the third dimension.
 * @param data A null pointer or a pointer to an existing array of length (end0 - beg0) * (end1 - beg1) * ninds
 */
SparseTile3DCCN::SparseTile3DCCN(size_t beg0, size_t end0, size_t beg1, size_t end1, size_t ninds, const std::vector<size_t> & inds, double * data)
: SparseTile3DBase(end0 - beg0, end1 - beg1, ninds, data), m_beg{beg0, beg1}, m_end{end0, end1}
{
    m_aux_pos = aux_pos_flag;
    if ( inds.size() < ninds ) {
        std::cerr << "error in SparseTile3DCCN constructor: inds.size() < ninds" << std::endl;
        throw std::runtime_error("error in SparseTile3DCCN constructor: inds.size() < ninds");
    }
    m_3rd_dim_inds.assign(inds.begin(), inds.begin() + ninds);
}

/**
 * @brief Default constructor for SparseTile3DCCN, which just sets everything to zero.
 */
SparseTile3DCCN::SparseTile3DCCN() : SparseTile3DBase(0, 0, 0), m_3rd_dim_inds(), m_beg{0, 0}, m_end{0, 0} {
    m_aux_pos = aux_pos_flag;
}

/**
 * @brief Gives the position of a right index value in this tile's list of right indices.
 *
 *  If index value j is in this tile's list, return its position in the list.
 *  Otherwise, return the number of right indices in the tile to signal that j was not found.
 *
 * @param j The right index value to search for.
 * @return The position of j in the list or the length of the list to signal that j was not found.
 */
size_t SparseTile3DCCN::right_ind_pos(size_t j) const {
    size_t jpos = 0;
    while (jpos < m_3rd_dim_inds.size()) {
        if (m_3rd_dim_inds[jpos] == j)
            break;
        jpos++;
    }
    return jpos;
}

/**
 * @brief Constructs a SparseTile2DCN object.
 *
 * @param beg The beginning index of the first dimension.
 * @param end The ending index of the first dimension.
 * @param ninds The number of indices for the second dimension.
 * @param inds A vector containing the indices for the second dimension.
 * @param data A null pointer or a pointer to an existing array of length (end - beg) * ninds
 */
SparseTile2DCN::SparseTile2DCN(size_t beg, size_t end, size_t ninds, const std::vector<size_t> & inds, double * data)
: SparseTile2DBase(end - beg, ninds, data), m_beg(beg), m_end(end)
{
    if ( inds.size() < ninds ) {
        std::cerr << "error in SparseTile2DCN constructor: inds.size() < ninds" << std::endl;
        throw std::runtime_error("error in SparseTile2DCN constructor: inds.size() < ninds");
    }
    m_2nd_dim_inds.assign(inds.begin(), inds.begin() + ninds);
}

/**
 * @brief Default constructor for SparseTile2DCN, which just sets everything to zero.
 */
SparseTile2DCN::SparseTile2DCN() : SparseTile2DBase(0, 0), m_beg(0), m_end(0), m_2nd_dim_inds() {
}

///**
// * @brief Write this tile's data into a chunk of a dense array.  Only the elements that this tile holds are modified.
// *
// * @param cm If true, the dense output array is assumed to be in column-major order; if false, it is assumed to be row-major.
// * @param na The number of rows in the dense chunk.
// * @param lda The leading dimension (stride between columns) of the dense array.
// * @param nb The number of columns in the dense chunk.
// * @param ldb The leading dimension (stride between columns) of the dense chunk.
// * @param dense_data A pointer to the dense array's data.
// */
//void SparseTile2DCN::write_data_into_dense_chunk(bool cm, size_t na, size_t lda, size_t nb, size_t ldb, double * dense_data) const {
//
//    throw std::runtime_error("error in SparseTile2DCN::write_data_into_dense_chunk: implementation may be incomplete");
//
//    // problem if the chunk has the wrong number of rows
//    if ( na != (m_end - m_beg) ) {
//        std::cerr << "error in SparseTile2DCN::write_data_into_dense_chunk: na != (m_end - m_beg)" << std::endl;
//        throw std::runtime_error("error in SparseTile2DCN::write_data_into_dense_chunk: na != (m_end - m_beg)");
//    }
//
//    // problem if the chunk does not have enough columns
//    for (size_t j : m_2nd_dim_inds) {
//        if ( j >= nb ) {
//            std::cerr << "error in SparseTile2DCN::write_data_into_dense_chunk: the chunk has insufficient columns" << std::endl;
//            throw std::runtime_error("error in SparseTile2DCN::write_data_into_dense_chunk: the chunk has insufficient columns");
//        }
//    }
//
//    // row-major case
//    if ( !cm ) {
//        const size_t nrows = m_end - m_beg;
//        for (size_t jpos = 0; jpos < m_2nd_dim_inds.size(); jpos++) {
//            const size_t j = m_2nd_dim_inds[jpos];
//            for (size_t i = 0; i < nrows; i++) {
//                dense_data[i * ldb + j] = m_dptr[i + nrows * jpos];
//            }
//        }
//    }
//
//    throw std::runtime_error("error in SparseTile2DCN::write_data_into_dense_chunk: implementation incomplete");
//
//}

/**
 * @brief Fills the tile with the given value.
 * @param val the value to fill the tile with
 */
void SparseTile2DBase::fill(const double val) {
    std::fill(m_dptr, m_dptr + size(), val);
    m_nrm1[0] = std::abs(val) * double(m_len[0]);
    m_nrm1[1] = std::abs(val) * double(m_len[1]);
}

/**
 * @brief Fills the tile with the given value.
 * @param val the value to fill the tile with
 */
void SparseTile3DBase::fill(const double val) {
    std::fill(m_dptr, m_dptr + size(), val);
    m_nrm1[0] = std::abs(val) * double(m_len[0]);
    m_nrm1[1] = std::abs(val) * double(m_len[1]);
    m_nrm1[2] = std::abs(val) * double(m_len[2]);
}

/**
 * @brief Evaluates the 1-norms along each dimension of the tile.
 * 
 *   The 1-norm for dimension i involves a sum along dimension i.
 *
 *   More precisely, the 1-norm along dimension i is defined as follows.
 *   Let P be the set of all possible settings for the indices other than i.
 *   For each p in P, let x_p be the sum of the absolute values of all
 *   elements whose non-i indices match p.
 *   Then the 1-norm along dimension i is the maximum of all the x_p.
 */
void SparseTile2DBase::evaluate_1norms() {

    m_nrm1[0] = 0.0;
    m_nrm1[1] = 0.0;

    if (empty()) return;

    for (size_t i1 = 0; i1 < m_len[1]; i1++) {
        double x = 0.0;
        for (size_t i0 = 0; i0 < m_len[0]; i0++) {
            x += std::abs( m_dptr[cmpd_index(i0, i1)] );
        }
        m_nrm1[0] = std::max(m_nrm1[0], x);
    }

    for (size_t i0 = 0; i0 < m_len[0]; i0++) {
        double x = 0.0;
        for (size_t i1 = 0; i1 < m_len[1]; i1++) {
            x += std::abs( m_dptr[cmpd_index(i0, i1)] );
        }
        m_nrm1[1] = std::max(m_nrm1[1], x);
    }

}

double SparseTile3DBase::do_1norm_sum(const size_t p0, const size_t p1, const size_t p2) const {
    double retval = 0.0;
    size_t ii[3] = {0, 0, 0};
    for (ii[p0] = 0; ii[p0] < m_len[p0]; ii[p0]++) {
        for (ii[p1] = 0; ii[p1] < m_len[p1]; ii[p1]++) {
            double x = 0.0;
            for (ii[p2] = 0; ii[p2] < m_len[p2]; ii[p2]++) {
                x += std::abs( m_dptr[cmpd_index(ii[0], ii[1], ii[2])] );
            }
            retval = std::max(retval, x);
        }
    }
    return retval;
}

/**
 * @brief Evaluates the 1-norms along each dimension of the tile.
 *
 *   The 1-norm for dimension i involves a sum along dimension i.
 *
 *   More precisely, The 1-norm along dimension i is defined as follows.
 *   Let P be the set of all possible settings for the indices other than i.
 *   For each p in P, let x_p be the sum of the absolute values of all
 *   elements whose non-i indices match p.
 *   Then the 1-norm along dimension i is the maximum of all the x_p.
 */
void SparseTile3DBase::evaluate_1norms() {

    if (empty()) return;

    m_nrm1[0] = do_1norm_sum(2, 1, 0);
    m_nrm1[1] = do_1norm_sum(2, 0, 1);
    m_nrm1[2] = do_1norm_sum(1, 0, 2);

}

/**
 * @brief Get the 1-norm along dimension 0 while holding dimension 1 fixed.
 * @param j The value to fix dimension 1's index to.
 * @return The desired 1-norm.
 */
double SparseTile2DBase::norm1_of_dim0_fixing_dim1(const size_t j) const {
    const size_t i1 = j;
    double retval = 0.0;
    for (size_t i0 = 0; i0 < m_len[0]; i0++) {
        retval += std::abs( m_dptr[cmpd_index(i0, i1)] );
    }
    return retval;
}

/**
 * @brief Get the 1-norm along dimension 1 while holding dimension 2 fixed.
 * @param j The value to fix dimension 2's index to.
 * @return The desired 1-norm.
 */
double SparseTile3DBase::norm1_of_dim1_fixing_dim2(const size_t j) const {
    double retval = 0.0;
    const size_t i2 = j;
    for (size_t i0 = 0; i0 < m_len[0]; i0++) {
        double x = 0.0;
        for (size_t i1 = 0; i1 < m_len[1]; i1++) {
            x += std::abs( m_dptr[cmpd_index(i0, i1, i2)] );
        }
        retval = std::max(retval, x);
    }
    return retval;
}

} // end namespace sgchol
