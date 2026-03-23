#include <iostream>
#include <exception>
#include <stdexcept>
#include <omp.h>
#include "shell_pair_info.hpp"
#include "utilities.hpp"

namespace sgchol {

/**
 * @brief Constructs a ShellPairInfo object.
 * 
 *   Note that this constructor does not prepare the diagonal values.
 * 
 * @param s1ind The shell index of the first shell.
 * @param s2ind The shell index of the second shell.
 * @param aopi The index of the first AO pair for this shell pair
 *             in the overall ordering of AO pairs.
 * @param shell_strts The starting AO indices for each shell.
 * @param shell_stops The stopping AO indices for each shell.
 */
ShellPairInfo::ShellPairInfo(const size_t s1ind, const size_t s2ind, const size_t aopi,
                const std::vector<size_t> & shell_strts,
                const std::vector<size_t> & shell_stops)
                : s1(s1ind), s2(s2ind), aop_start(aopi), max_diag_val(-1.0) {

    // get starts and ranges for the two shells's AO indices
    start1 = shell_strts.at(s1);
    start2 = shell_strts.at(s2);
    range1 = shell_stops.at(s1) - start1;
    range2 = shell_stops.at(s2) - start2;

}

/**
 * @brief Fills the diagonal values for all lower-triangle AO pairs in this shell pair.
 * @param engine The IntEngineBase object used to calculate the diagonal values.
 * @param workspace The workspace vector used to store intermediate results.
 */
void ShellPairInfo::fill_diag_lt(sgchol::IntEngineBase * engine, std::vector<double> & workspace) {
    if ( s1 < s2 ) { // we are expecting to only find lower triangle shell pairs
        #pragma omp critical
        {
            std::string m1("Error in ShellPairInfo::fill_diag_lt: ");
            std::string m2("encountered upper triangular shell pair");
            std::cerr << m1 << m2 << std::endl;
            throw std::runtime_error(m1 + m2);
        }
    }
    if ( diag_vals ) {
        diag_vals->resize(naop());
        std::fill(diag_vals->begin(), diag_vals->end(), 0.0);
    } else {
        diag_vals.reset( new std::vector<double>(naop(), 0.0) );
    }
    engine->fill_block(s1, s2, s1, s2, workspace);
    //                  p,  q,  p,  q
    //                  p,  q,  r,  s
    const size_t prange = range1;
    const size_t qrange = range2;
    const size_t pstride = 1;
    const size_t qstride = pstride * prange;
    const size_t rstride = qstride * qrange;
    const size_t sstride = rstride * prange;
    max_diag_val = workspace.at(0);
    size_t valcount = 0;
    for (size_t q = 0; q < qrange; q++) {
        const size_t pstart = ( s1 == s2 ? q : 0 ); // lower triangle AO pairs only
        for (size_t p = pstart; p < prange; p++, valcount++) {
            const double val = workspace.at( p * pstride + q * qstride + p * rstride + q * sstride );
            if ( s1 == s2 ) {
                diag_vals->at(sgchol::cmpd_p_le_q_lt_n(q, p, prange)) = val;
            } else {
                diag_vals->at(p * pstride + q * qstride) = val;
            }
            if (val > max_diag_val) {
                max_diag_val = val;
            }
        }
    }
    if (max_diag_val < 0.0) {
        std::cerr << "Error in ShellPairInfo::fill_diag_lt: max_diag_val is negative with value " << max_diag_val << std::endl;
        throw std::runtime_error("Error in ShellPairInfo::fill_diag_lt: max_diag_val is negative");
    }
    if (valcount != naop()) {
        std::cerr << "Error in ShellPairInfo::fill_diag_lt: valcount is " << valcount << " but naop() is " << naop() << std::endl;
        throw std::runtime_error("Error in ShellPairInfo::fill_diag_lt: valcount is not equal to naop()");
    }
}

/**
 * @brief Prepares vectors holding the p >= q indices for all lower-triangle AO pairs in this shell pair.
 *
 *  Note that the indices this function supplies include the offset for the shell start.
 *
 * @param pvals On exit, this vector will hold the p indices for all lower-triangle AO pairs in this shell pair.
 * @param qvals On exit, this vector will hold the q indices for all lower-triangle AO pairs in this shell pair.
 */
void ShellPairInfo::get_p_and_q_vals(std::vector<size_t> & pvals, std::vector<size_t> & qvals) const {
    if (s1 < s2) {
        std::cerr << "Error in ShellPairInfo::get_p_and_q_vals: encountered upper triangular shell pair" << std::endl;
        throw std::runtime_error("Error in ShellPairInfo::get_p_and_q_vals: encountered upper triangular shell pair");
    }
    pvals.resize(naop());
    qvals.resize(naop());
    size_t x = 0;
    if (s1 == s2) {
        for (size_t q = 0; q < range1; q++) {
            for (size_t p = q; p < range1; p++, x++) {
                pvals.at(x) = start1 + p;
                qvals.at(x) = start1 + q;
                if ( cmpd_p_le_q_lt_n(q, p, range1) != x ) {
                    std::cerr << "Error in ShellPairInfo::get_p_and_q_vals: cmpd_p_le_q_lt_n(q, p, range1) != x" << std::endl;
                    throw std::runtime_error("Error in ShellPairInfo::get_p_and_q_vals: cmpd_p_le_q_lt_n(q, p, range1) != x");
                }
            }
        }
    } else {
        for (size_t q = 0; q < range2; q++) {
            for (size_t p = 0; p < range1; p++, x++) {
                pvals.at(x) = start1 + p;
                qvals.at(x) = start2 + q;
            }
        }
    }
    if ( x != naop() ) {
        std::cerr << "Error in ShellPairInfo::get_p_and_q_vals: x != naop()" << std::endl;
        throw std::runtime_error("Error in ShellPairInfo::get_p_and_q_vals: x != naop()");
    }
}

} // end namespace sgchol
