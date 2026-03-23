#include <cstdlib>
#include <Accelerate.h>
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

  // get conj/transpose status for a
  enum CBLAS_TRANSPOSE ta_int = CblasNoTrans;
  if ( ta == 't' || ta == 'T' )
    ta_int = CblasTrans;
  if ( ta == 'c' || ta == 'C' )
    ta_int = CblasConjTrans;

  // get conj/transpose status for b
  enum CBLAS_TRANSPOSE tb_int = CblasNoTrans;
  if ( tb == 't' || tb == 'T' )
    tb_int = CblasTrans;
  if ( tb == 'c' || tb == 'C' )
    tb_int = CblasConjTrans;

  // call cblas
  cblas_dgemm(CblasColMajor, ta_int, tb_int, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);

}

void limit_threads(size_t nthreads) {
  // There currently does not seem to be a good way to control the number of
  // threads used by the Accelerate framework on the fly.
  // There is a claim that the environment variable VECLIB_MAXIMUM_THREADS
  // can be used, but that's not going to let us dynamically change the number
  // of threads Accelerate uses for different parts of the code.
}

void remove_thread_limit() {
  // There currently does not seem to be a good way to control the number of
  // threads used by the Accelerate framework on the fly.
  // There is a claim that the environment variable VECLIB_MAXIMUM_THREADS
  // can be used, but that's not going to let us dynamically change the number
  // of threads Accelerate uses for different parts of the code.
}

// On MacOS, the Accelerate framework does not provide a way to call serial
// versions of the BLAS routines. Therefore, we just map the serial versions
// to the parallel versions and rely on Accelerate to handle it.
// This may not be optimal, but we are assuming macOS is being used as a
// development platform where performance is not critical.

namespace ser { // serial versions

  double ddot(size_t n, const double * dx, size_t incx, const double * dy, size_t incy) {
    return sgchol::blas::ddot(n, dx, incx, dy, incy);
  }

  void dscal(size_t n, double da, double * dx, size_t incx) {
    sgchol::blas::dscal(n, da, dx, incx);
  }

  void daxpy(size_t n, double da, const double * dx, size_t incx, double * dy, size_t incy) {
    sgchol::blas::daxpy(n, da, dx, incx, dy, incy);
  }

  void dswap(size_t n, double * dx, size_t incx, double * dy, size_t incy) {
    sgchol::blas::dswap(n, dx, incx, dy, incy);
  }

  size_t idamax(size_t n, const double * dx, size_t incx) {
    return sgchol::blas::idamax(n, dx, incx);
  }

  void dgemm(char ta, char tb, size_t m, size_t n, size_t k,
              double alpha, const double * a, size_t lda,
                            const double * b, size_t ldb,
              double beta, double * c, size_t ldc) {
    sgchol::blas::dgemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
  }

} // end namespace ser

} // end namespace blas

} // end namespace sgchol