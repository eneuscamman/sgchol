#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <exception>
#include <stdexcept>
#include <mkl.h>
#include <omp.h>
#include "../blas_interface.hpp"

namespace sgchol {

namespace blas {

double ddot(size_t n, const double * dx, size_t incx, const double * dy, size_t incy) {
  return cblas_ddot(n, dx, incx, dy, incy);
}

void dscal(size_t n, double da, double * dx, size_t incx) {
  cblas_dscal(n, da, dx, incx);
}

void daxpy(size_t n, double da, const double * dx, size_t incx, double * dy, size_t incy) {
  cblas_daxpy(n, da, dx, incx, dy, incy);
}

void dswap(size_t n, double * dx, size_t incx, double * dy, size_t incy) {
  cblas_dswap(n, dx, incx, dy, incy);
}

size_t idamax(size_t n, const double * dx, size_t incx) {
  return static_cast<size_t>( cblas_idamax(n, dx, incx) );
}

void dgemm(char ta, char tb, size_t m, size_t n, size_t k,
           double alpha, const double * a, size_t lda,
                         const double * b, size_t ldb,
           double beta, double * c, size_t ldc) {

  // ensure MKL_INT is the size we think it is
  if ( sizeof(MKL_INT) != sizeof(size_t) ) {
    std::cerr << "MKL_INT is a different size than size_t.\nAre you sure you linked MKL correctly?" << std::endl;
    throw std::runtime_error("unexpected size of MKL_INT");
  }

  // ensure that the dimensions are not too large
  const size_t z = 1000000000;
  if ( m > z || n > z || k > z ) {
    std::cerr << "dgemm called with m = " << m << std::endl;
    std::cerr << "                  n = " << n << std::endl;
    std::cerr << "                  k = " << k << std::endl;
    std::cerr << "At least one of these dimensions is dangerously large.  Aborting." << std::endl;
    throw std::runtime_error("sgchol::blas::dgemm called with a dangerously large dimension");
  }

  //std::cout << "     SIZE_MAX is " << std::setw(20) <<  SIZE_MAX    << std::endl;
  //std::cout << "we will limit to " << std::setw(20) << (SIZE_MAX/4) << std::endl;
  //std::cout << std::endl;
  //std::cout << "size of     int -- " << sizeof(int) << std::endl;
  //std::cout << "size of  size_t -- " << sizeof(size_t) << std::endl;
  //std::cout << "size of MKL_INT -- " << sizeof(MKL_INT) << std::endl;
  //std::cout << std::endl;

  // Here is the MKL specification for cblas_dgemm
  //
  //    void cblas_dgemm (const CBLAS_LAYOUT Layout,
  //                      const CBLAS_TRANSPOSE transa,
  //                      const CBLAS_TRANSPOSE transb,
  //                      const MKL_INT m,
  //                      const MKL_INT n,
  //                      const MKL_INT k,
  //                      const double alpha,
  //                      const double *a,
  //                      const MKL_INT lda,
  //                      const double *b,
  //                      const MKL_INT ldb,
  //                      const double beta,
  //                      double *c,
  //                      const MKL_INT ldc);

  // get conj/transpose status for a
  CBLAS_TRANSPOSE ta_int = CblasNoTrans;
  if ( ta == 't' || ta == 'T' )
    ta_int = CblasTrans;
  if ( ta == 'c' || ta == 'C' )
    ta_int = CblasConjTrans;

  // get conj/transpose status for b
  CBLAS_TRANSPOSE tb_int = CblasNoTrans;
  if ( tb == 't' || tb == 'T' )
    tb_int = CblasTrans;
  if ( tb == 'c' || tb == 'C' )
    tb_int = CblasConjTrans;

  // convert the input integers into the correct type
  MKL_INT mm = m;
  MKL_INT nn = n;
  MKL_INT kk = k;
  MKL_INT ldaa = lda;
  MKL_INT ldbb = ldb;
  MKL_INT ldcc = ldc;

  // call cblas
  cblas_dgemm(CblasColMajor, ta_int, tb_int, mm, nn, kk, alpha, a, ldaa, b, ldbb, beta, c, ldcc);

}

/**
 * @brief Determines the value of the variable we will use as MKL's maximum number of threads.
 *
 * The maximum number of threads is simply the number that appear in a standard OpenMP parallel region.
 *
 * @return The number of threads.
 */
int initial_threads_for_mkl() {
  int nthreads = 1;
  #pragma omp parallel
  {
    const int tid = omp_get_thread_num();
    if ( tid == 0 ) {
      nthreads = omp_get_num_threads();
    }
  }
  return nthreads;
}

static int sgchol_mkl_nthreads = initial_threads_for_mkl();

void limit_threads(size_t nthreads) {

  //// save the current number of threads
  //if ( omp_in_parallel() ) {
  //  const int tid = omp_get_thread_num();
  //  if ( tid == 0 ) {
  //    sgchol_mkl_nthreads = mkl_get_max_threads();
  //  }
  //  #pragma omp barrier
  //} else {
  //  sgchol_mkl_nthreads = mkl_get_max_threads();
  //}

  // tell MKL to use a fixed number of threads
  mkl_set_dynamic(0);

  if ( omp_in_parallel() ) {
    #pragma omp barrier
  }

  // set the number of threads for MKL to use
  if ( omp_in_parallel() ) {
    mkl_set_num_threads_local(nthreads);
  } else {
    mkl_set_num_threads(nthreads);
  }

}

void remove_thread_limit() {

  // set the number of threads for MKL to use
  mkl_set_num_threads(sgchol_mkl_nthreads);

  if ( omp_in_parallel() ) {
    #pragma omp barrier
  }

  // tell MKL that it may dynamically adjust the number of threads
  mkl_set_dynamic(1);

  if ( omp_in_parallel() ) {
    #pragma omp barrier
  }

  // stop limiting the local number of threads
  mkl_set_num_threads_local(0);

}

} // end namespace blas

} // end namespace sgchol
