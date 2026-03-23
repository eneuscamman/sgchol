#include <memory>
#include <iostream>
#include <cstdlib>
#include <string>
#include <exception>
#include <stdexcept>
#include <omp.h>
#include "tiled_cf.hpp"
#include "timers.hpp"
#include "batched_cholesky.hpp"
#include "element_handling.hpp"
#include "libint_interface/li_interface.hpp"

namespace sgchol {

namespace detail {

    /**
     * @brief Used to hold the sparse tiled L^{J}_{x,y} Cholesky tensor ready for use in various functions.
     */
    std::unique_ptr<TiledCholFacJJxxyy> stored_LJxy;

}

/**
 * @brief Deallocate the stored sparse tiled L^{J}_{x,y} Cholesky tensor.
 */
void free_LJxy() {
    detail::stored_LJxy.reset();
}

/**
 * @brief Return a const reference to the stored sparse tiled L^{J}_{x,y} Cholesky tensor.
 * @param nao If provided and nonzero, the number of atomic orbitals will be checked against the stored tensor.
 * @return A const reference to the stored sparse tiled L^{J}_{x,y} Cholesky tensor.
 */
const TiledCholFacJJxxyy & get_stored_LJxy(const size_t nao) {
    
    // make sure the sparse tiled LJxy tensor has been prepared
    if ( ! detail::stored_LJxy ) {
        std::cerr << "error in get_stored_LJxy: detail::stored_LJxy is not ready" << std::endl;
        throw std::runtime_error("error in get_stored_LJxy: detail::stored_LJxy is not ready");
    }

    // make sure the number of AOs is correct
    if ( nao != 0 && nao != detail::stored_LJxy->nao() ) {
        std::cerr << "error in get_stored_LJxy: nao does not match the number of AOs in the prepared LJxy" << std::endl;
        throw std::runtime_error("error in get_stored_LJxy: nao does not match the number of AOs in the prepared LJxy");
    }
    
    // return a const reference to the stored LJxy tensor
    return *detail::stored_LJxy;

}

/**
 * @brief Prepares and stores the sparse tiled L^{J}_{x,y} Choelsky tensor.
 *
 * @param basis The AO basis set to use.
 * @param xyz The atom coordinates in Angstroms in pyscf format.
 * @param tol The tolerance to use in the Cholesky factorization.
 * @param use_disk Whether to use disk storage for intermediate data.
 * @return The number of atomic orbitals.
 */
size_t prepare_LJxy(const std::string & basis, const std::string & xyz, const double tol, const bool use_disk) {
    PrintOnDestructTimer timer("prepare sparse tiled LJxy");
    timer.toggle();
    free_LJxy();
    const bool verbose = false;
    const std::string xyz_file_str = pyscf_xyz_to_xyz_file_str(xyz);
    auto ie = sgchol::get_libint_int_engine(xyz_file_str, basis);
    auto fac = sgchol::batched_chol(ie.get(), tol, verbose, use_disk);
    detail::stored_LJxy.reset( new TiledCholFacJJxxyy(fac, xyz, basis) );
    return detail::stored_LJxy->nao();
}

} // end namespace sgchol
