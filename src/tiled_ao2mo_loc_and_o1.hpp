/**
 * @file tiled_ao2mo_loc_and_o1.hpp
 * @brief Header file for AO-to-MO two-electron integral transformations with localized MOs and O(1)-range MOs.
 */

#ifndef SGCHOLESKY_TILED_AO2MO_LOC_AND_O1_HPP
#define SGCHOLESKY_TILED_AO2MO_LOC_AND_O1_HPP

#include <vector>
#include <memory>
#include <map>
#include <string>
#include <utility>
#include <cstdlib>

namespace sgchol {

void tiled_ao2mo_loc_and_o1(const size_t nao, const char lc,
                            const std::map<char, std::pair<size_t, const double *> > & mocoeffs,
                            const std::vector<std::string> & tei_requests,
                            const std::vector<double *> & output_arrays);

} // end namespace sgchol

#endif