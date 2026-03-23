#include <cstdlib>
#include <string>
#include "tiled_cf.hpp"

namespace sgchol {

/**
 * @brief Constructs a TiledCholFacJJBase object.
 *
 * @param ncf The number of cholesky factors.
 * @param tol The tolerance used in the cholesky factorization.
 * @param Jcsize The size to use for the cholesky factor index chunks.
 * @param xyz The pyscf-style atom coordinates in Angstroms.
 * @param basis The name of the AO basis set.
 */
TiledCholFacJJBase::TiledCholFacJJBase(size_t ncf, double tol, size_t Jcsize, const std::string & xyz, const std::string & basis)
: m_aotg(xyz, basis)
{
    
    // Set the number of cholesky factors
    m_ncf = ncf;

    // Set the tolerance used by the cholesky factorization
    m_tol = tol;

    // Set the size of a Cholesky factor index chunk
    m_Jchunksize = Jcsize;

    // Set the amount of padding needed so that J breaks evenly into chunks
    m_Jpad = 0;
    while ( (m_ncf + m_Jpad) % m_Jchunksize != 0 ) { m_Jpad++; }

    // Set the number of Choelsky factor index chunks
    m_JJend = (m_ncf + m_Jpad) / m_Jchunksize;

}

} // end namespace sgchol
