#include <iostream>
#include <iomanip>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>
#include <map>
#include <utility>
#include <cstdlib>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <sgcholesky.hpp>
#include <sgchol_detail/fileio/scratch_handling.hpp>
#include <sgchol_detail/tiled_cf.hpp>
#include <sgchol_detail/tiled_cf_JK_build.hpp>
#include <sgchol_detail/tiled_ao2mo_loc_and_o1.hpp>
#include <sgchol_detail/local_jk/local_rhf_jk_build.hpp>
#include <sgchol_detail/eri_vault.hpp>

void cysgchol_prep_bc_for_full_3index(const std::string & basis,
                                      const std::string & xyz,
                                      const double tol,
                                      size_t & nao,
                                      size_t & nfac,
                                      size_t & nsig_aop)
{

  // perform the batched cholesky and put the results on disk
  sgchol::BatchedResult br = sgchol::batched_chol(basis, xyz, tol);
  sgchol::write_to_scratch("bcforcy_pvals.sgchol_data", *br.pvals);
  sgchol::write_to_scratch("bcforcy_qvals.sgchol_data", *br.qvals);
  sgchol::write_to_scratch("bcforcy_L.sgchol_data", *br.L);

  // set the number of AOs, cholesky factors, and significant AO pairs
  nao = br.nao;
  nfac = br.nfactor;
  nsig_aop = br.nsig_aop;

}

void cysgchol_fill_full_3index(const size_t nao,
                               const size_t nfac,
                               const size_t nsig_aop,
                               double * const full3index)
{

  // create a buffer to read into
  const size_t buff_size = 64 * nsig_aop;
  std::vector<double> buff(buff_size, 0.0);

  // read in the p and q values
  std::vector<size_t> pvals, qvals;
  sgchol::read_from_scratch("bcforcy_pvals.sgchol_data", pvals);
  sgchol::read_from_scratch("bcforcy_qvals.sgchol_data", qvals);
  if ( pvals.size() != nsig_aop || qvals.size() != nsig_aop ) {
    std::cerr << "cysgchol_fill_full_3index: vector size mismatch for pvals or qvals" << std::endl;
    throw std::runtime_error("cysgchol_fill_full_3index: vector size mismatch for pvals or qvals");
  }

  // initialize a counter for the number of factors read
  size_t nfread = 0;
  size_t total_read = 0;

  // read in the L values
  sgchol::ScratchVectorReadBuffer<double> fbuff("bcforcy_L.sgchol_data");
  if ( fbuff.size() != nfac * nsig_aop ) {
    std::cerr << "cysgchol_fill_full_3index: vector size mismatch with file bcforcy_L" << std::endl;
    throw std::runtime_error("cysgchol_fill_full_3index: vector size mismatch with file bcforcy_L");
  }
  while ( fbuff.more_to_read() ) {
    
    // read in the next batch of cholesky factors
    const size_t nread = fbuff.read_into_buffer(buff);
    if ( nread % nsig_aop != 0 ) {
      std::cerr << "cysgchol_fill_full_3index: read size mismatch with nsig_aop" << std::endl;
      throw std::runtime_error("cysgchol_fill_full_3index: read size mismatch with nsig_aop");
    }
    total_read += nread;

    // Expand the compactly-stored cholesky factors into the full 3-index tensor.
    //    Note to self: L's fast index goes over the significant AO pairs.
    //    Note to self: L's slow index goes over the cholesky factors.
    for (size_t i = 0; i * nsig_aop < nread; i++, nfread++) {
      if ( nfread >= nfac ) {
        std::cerr << "cysgchol_fill_full_3index: read more factors than expected" << std::endl;
        throw std::runtime_error("cysgchol_fill_full_3index: read more factors than expected");
      }
      for (size_t j = 0; j < nsig_aop ; j++) {
        const double val = buff.at(i * nsig_aop + j);
        const size_t p = pvals.at(j);
        const size_t q = qvals.at(j);
        full3index[ p + q * nao + nao * nao * nfread] = val;
        full3index[ q + p * nao + nao * nao * nfread] = val;
      }
    }

  }

  // ensure that we read in the expected amount of data
  if (total_read != nfac * nsig_aop) {
    std::cerr << "cysgchol_fill_full_3index: read size mismatch with nfac * nsig_aop" << std::endl;
    throw std::runtime_error("cysgchol_fill_full_3index: read size mismatch with nfac * nsig_aop");
  }

}

size_t cysgchol_prepare_LJxy(const std::string & basis,
                             const std::string & xyz,
                             const double tol,
                             const int use_disk) {

  return sgchol::prepare_LJxy(basis, xyz, tol, (use_disk != 0));

}

void cysgchol_free_LJxy() {
  sgchol::free_LJxy();
}

void cysgchol_clear_eri_vault() {
  sgchol::ERIVault::get_vault("", ""); // passing empty strings destroys the current vault
}

void cysgchol_build_J_and_K(const size_t nao,
                            const size_t nocc,
                            const std::vector<double> & mocoeff,
                            double * Jmat,
                            double * Kmat) {

  sgchol::sparse_tiled_coul_J_and_exch_K(nao, nocc, mocoeff, Jmat, Kmat);

}

void cysgchol_build_J_and_K_local(const std::string & xyz,
                                  const std::string & basis,
                                  const size_t nao,
                                  const size_t nocc,
                                  const double tol,
                                  const std::vector<double> & mocoeff,
                                  double * Jmat,
                                  double * Kmat,
                                  const bool verbose) {

  sgchol::local_rhf_jk_build(xyz, basis, nao, nocc, tol, mocoeff.data(), Jmat, Kmat, verbose);

}

void cysgchol_tiled_ao2mo_loc_and_o1(const size_t nao,
                                     const std::string & lc_str,
                                     const std::string & all_chars,
                                     const double * moc_start_stop,
                                     const double * all_moc,
                                     const std::string & all_tei_requests,
                                     const std::vector<double *> & output_arrays) {

  // get the local character code
  if (lc_str.size() != 1) {
    std::cerr << "cysgchol_tiled_ao2mo_loc_and_o1: lc_str should be a single character" << std::endl;
    throw std::runtime_error("cysgchol_tiled_ao2mo_loc_and_o1: lc_str should be a single character");
  }
  const char lc = lc_str.at(0);

  // get the vector of two-electron integral requests
  if (all_tei_requests.size() % 4 != 0) {
    std::cerr << "cysgchol_tiled_ao2mo_loc_and_o1: all_tei_requests should have a length that is a multiple of 4" << std::endl;
    throw std::runtime_error("cysgchol_tiled_ao2mo_loc_and_o1: all_tei_requests should have a length that is a multiple of 4");
  }
  std::vector<std::string> tei_requests;
  for (size_t i = 0; i < all_tei_requests.size(); i += 4) {
    tei_requests.push_back(all_tei_requests.substr(i, 4));
  }
  if (tei_requests.size() != output_arrays.size()) {
    std::cerr << "cysgchol_tiled_ao2mo_loc_and_o1: tei_requests and output_arrays should have the same length" << std::endl;
    throw std::runtime_error("cysgchol_tiled_ao2mo_loc_and_o1: tei_requests and output_arrays should have the same length");
  }

  // create the map from character codes to MO coefficient information
  std::map<char, std::pair<size_t, const double *> > moc_map;
  for (size_t i = 0; i < all_chars.size(); i++) {
    const char c = all_chars.at(i);
    const size_t start = moc_start_stop[i];
    const size_t stop  = moc_start_stop[i+1];
    if ((stop - start) % nao != 0) {
      std::cerr << "cysgchol_tiled_ao2mo_loc_and_o1: MO coefficient vector length mismatch with number of AOs" << std::endl;
      throw std::runtime_error("cysgchol_tiled_ao2mo_loc_and_o1: MO coefficient vector length mismatch with number of AOs");
    }
    const size_t nmo = (stop - start) / nao;
    moc_map[c] = std::make_pair(nmo, all_moc + start);
  }

  // perform the integral transformations
  sgchol::tiled_ao2mo_loc_and_o1(nao, lc, moc_map, tei_requests, output_arrays);

}
