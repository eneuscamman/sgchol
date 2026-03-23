#include <iostream>
#include <iomanip>
#include <sstream>
#include <vector>
#include <exception>
#include <stdexcept>
#include "../batched_cholesky.hpp"
#include "../timers.hpp"
#include "../element_handling.hpp"
#include "../libint_interface/li_interface.hpp"
#include "bc_manager.hpp"

/**
 * @brief Computes the Cholesky decomposition of the two-electron integrals provided by the integral engine.
 * 
 *  The two-electron integrals are also known as the electron repulsion integrals (ERIs).
 *
 *  This batched implementation proceeds in four stages:
 *    1. Examining one batch of AO pairs at a time, determine the AO pairs to use as pivots.
 *    2. The pivots in hand, construct the pivot block of what will become the Cholesky factors.
 *    3. Perform a dense matrix Cholesky decomposition on the pivot block.
 *    4. Fill in the remaining rows of the Cholesky factor matrix.
 *
 *  Much of this algorithm is based on the "FIG. 1" approach in:
 *
 *    Folkestad, Kjonstad, and Koch, J. Chem. Phys. 150, 194112 (2019).
 *    https://doi.org/10.1063/1.5083802
 *
 *  The main difference is that, here, the final evaluation of the Cholesky factors
 *  is performed by BLAS-3 dense matrix Cholesky decomposition in the pivot block
 *  followed by a BLAS-3 follow-up Cholesky outside the pivot block.
 *  This contrasts with Folkestad et al's RI-based approach to the final evaluation
 *  of the Cholesky factors.
 *  The approach here is not necessarily faster, but it should achieve the same
 *  asymptotic scaling and it avoids asking the integral engine for anything other
 *  than two-electron integral evaluations.
 * 
 *  The memory footprint is kept small in two ways.
 *  First, we avoid evaluating ERIs that are not needed to achieve the requested accuracy.
 *  Second, we use disk storage to avoid holding all batches' ERIs in memory at once.
 *  During stage 1, only the ERIs for one batch of AO pairs at a time are held in memory.
 *  Once a batch's pivots are determined, the in-memory ERIs that will be needed later are disked.
 *  In stage 2, the pivot block is constructed by loading from disk one batch at a time.
 *  Stage 4 uses the disked ERIs where it can and calculates other ERIs as needed.
 * 
 * @param engine A pointer to the integral engine that evaluates ERIs.
 * @param tol Cholesky-approximated two-electron integral values should be accurate to within tol.
 * @param verbose Whether to print more details.
 * @param use_disk Whether to use disk storage for saved ERIs.
 * @return An object containing the Cholesky factorization of the two-electron integrals.
 */
sgchol::BatchedResult sgchol::batched_chol_new(sgchol::IntEngineBase * engine, const double tol, const bool verbose, const bool use_disk) {

    // time how long the full batched cholesky decomposition takes
    sgchol::PrintOnDestructTimer timer("Batched Cholesky decomposition");
    timer.toggle();

    // get an object that will hold the results
    BatchedResult result;

    {

        // construct the object that will manage the batched Cholesky decomposition algorithm
        sgchol::BatchedCholManager bcm(engine, tol, verbose, use_disk);

        // run the algorithm to evaluate the Cholesky factorization
        bcm.run(engine, result);

    } // timers inside bcm will be destroyed and print their times here

    // return the result
    std::cout << "\nBatched Cholesky decomposition complete." << std::endl;
    return result;

}

/**
 * @brief Performs batched cholesky using the requested basis, geometry, and integral engine backend.
 * 
 * @param basis The AO basis set to use.
 * @param xyz The string specifying the molecular geometry.
 * @param tol The accuracy tolerance for the Cholesky-approximated two-electron integrals.
 * @param ie_backend The integral engine backend to use. Default is "default".
 * @param xyz_tyle The style of the xyz string, either "pyscf" (the default) or "libint".
 * @param verbose Whether to print more details.  Default is false.
 * @return An object containing the Cholesky factorization of the two-electron integrals.
 */
sgchol::BatchedResult sgchol::batched_chol(const std::string & basis,
                                           const std::string & xyz,
                                           const double tol,
                                           const std::string & ie_backend, // = "default"
                                           const std::string & xyz_style,  // = "pyscf"
                                           const bool verbose)             // = false
{

    // convert the xyz string to the xyz file format
    std::string xyzf = xyz;
    if (xyz_style == "pyscf") {
        xyzf = sgchol::pyscf_xyz_to_xyz_file_str(xyz);
    } else if (xyz_style != "libint") {
        std::cerr << "Unrecognized xyz_style: " << xyz_style << std::endl;
        throw std::runtime_error("Unrecognized xyz_style: " + xyz_style);
    }

    // get the integral engine (for now, only libint is supported)
    std::shared_ptr<IntEngineBase> ie;
    if (ie_backend == "default" || ie_backend == "libint") {
        ie = get_libint_int_engine(xyzf, basis);
    } else {
        std::cerr << "Unrecognized ie_backend: " << ie_backend << std::endl;
        throw std::runtime_error("Unrecognized ie_backend: " + ie_backend);
    }

    // perform the batched cholesky decomposition and return the result
    return batched_chol_new(ie.get(), tol, verbose);

}