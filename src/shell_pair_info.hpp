#ifndef SGCHOLESKY_SHELL_PAIR_INFO_HPP
#define SGCHOLESKY_SHELL_PAIR_INFO_HPP

#include <memory>
#include <vector>
#include <cstdlib>
#include "int_engine_base.hpp"

namespace sgchol {

/**
 * @class ShellPairInfo
 * @brief Stores useful information about a shell pair.
 */
class ShellPairInfo {
    
public:

    /**
     * @brief The shell indices of the pair.
     */
    size_t s1, s2;
    
    /**
     * @brief The starting AO indices for each shell.
     */
    size_t start1, start2;

    /**
     * @brief The number of AO indices for each shell.
     */
    size_t range1, range2;

    /**
     * @brief The maximum diagonal value for this shell pair.
     */
    double max_diag_val;

    /**
     * @brief The index of the first AO pair for this shell pair.
     *
     *   Each shell pair consists of a set of AO pairs.
     *   In applications, there may be an overall ordering of
     *   the AO pairs. Assuming that all AO pairs for one
     *   shell pair are contiguous in this overall ordering,
     *   this variable stores the index of the first AO pair
     *   in the ordering that belongs to this shell pair.
     */
    size_t aop_start;
    
    /**
     * @brief The diagonal values for this shell pair.
     */
    std::shared_ptr<std::vector<double> > diag_vals;

    /**
     * @brief Returns the number of AO pairs within this shell pair.
     * @return The number of AO pairs within this shell pair.
     */
    size_t naop() const {
        if ( s1 == s2 )
            return ( range1 * (range1 + 1) ) / 2;
        return range1 * range2;
    }

    ShellPairInfo(const size_t s1ind, const size_t s2ind, const size_t aopi,
                  const std::vector<size_t> & shell_strts,
                  const std::vector<size_t> & shell_stops);

    void fill_diag_lt(sgchol::IntEngineBase * engine, std::vector<double> & workspace);

    void get_p_and_q_vals(std::vector<size_t> & pvals, std::vector<size_t> & qvals) const;

};

/**
 * @brief Compares the diagonal elements of two ShellPairInfo objects.
 * 
 * This function checks if the first object's diagonal element is greater than
 * that of the second object.  If so, it returns true; otherwise, it returns false.
 * This function can be used when sorting ShellPairInfo objects in descending order
 * of their diagonal elements.
 * 
 * @param lhs The first ShellPairInfo object.
 * @param rhs The second ShellPairInfo object.
 * @return True if the diagonal element of lhs is greater than the diagonal element of rhs, false otherwise.
 */
inline bool grtr_sp_diags(const sgchol::ShellPairInfo & lhs, const sgchol::ShellPairInfo & rhs) {
    return lhs.max_diag_val > rhs.max_diag_val;
}

} // end namespace sgchol

#endif