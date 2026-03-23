#ifndef SGCHOLESKY_LOCAL_RHF_JK_BUILD_HPP
#define SGCHOLESKY_LOCAL_RHF_JK_BUILD_HPP

#include <cstddef>
#include <vector>
#include <string>

namespace sgchol {

// forward declarations
class AOTileGrouper;
class SparseTile2DCC;

std::vector<SparseTile2DCC> rhf_dm_tiles(const sgchol::AOTileGrouper & aotg, const size_t nmo, const double * const C, const double mo_cutoff_thresh);

void local_rhf_jk_build(const std::string & xyz, const std::string & basis, const size_t nao, const size_t nmo, const double tol,
                        const double * const C, double * const J, double * const K, const bool verbose = false);

} // end namespace sgchol

#endif