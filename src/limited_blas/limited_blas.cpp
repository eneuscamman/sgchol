#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <iostream>
#include "lb_typedefs.h"

extern "C" {  

doublereal modified_ddot(integer *n, doublereal *dx, integer *incx, doublereal *dy, integer *incy);

int modified_dscal(integer *n, doublereal *da, doublereal *dx, integer *incx);

int modified_daxpy(integer *n, doublereal *da, doublereal *dx, 
 	               integer *incx, doublereal *dy, integer *incy);

int modified_dswap(integer *n, doublereal *dx, integer *incx, 
	                 doublereal *dy, integer *incy);

integer modified_idamax(integer *n, doublereal *dx, integer *incx);

int modified_dgemm(char *transa, char *transb, integer *m, integer *
	n, integer *k, doublereal *alpha, doublereal *a, integer *lda, 
	doublereal *b, integer *ldb, doublereal *beta, doublereal *c__, 
	integer *ldc);

}

namespace sgchol {

namespace blas {

double ddot(size_t n, const double * dx, size_t incx, const double * dy, size_t incy) {
  integer nn = n;
  integer incxx = incx;
  integer incyy = incy;
  return modified_ddot(&nn, (doublereal *)dx, &incxx, (doublereal *)dy, &incyy);
}

void dscal(size_t n, double da, double * dx, size_t incx) {
  integer nn = n;
  integer incxx = incx;
  doublereal daa = da;
  modified_dscal(&nn, &daa, (doublereal *)dx, &incxx);
}

void daxpy(size_t n, double da, const double * dx, size_t incx, double * dy, size_t incy) {
  integer nn = n;
  doublereal daa = da;
  integer incxx = incx;
  integer incyy = incy;
  modified_daxpy(&nn, &daa, (doublereal *)dx, &incxx, (doublereal *)dy, &incyy);
}

void dswap(size_t n, double * dx, size_t incx, double * dy, size_t incy) {
  integer nn = n;
  integer incxx = incx;
  integer incyy = incy;
  modified_dswap(&nn, (doublereal *)dx, &incxx, (doublereal *)dy, &incyy);
}

size_t idamax(size_t n, const double * dx, size_t incx) {
  integer nn = n;
  integer incxx = incx;
  integer r = modified_idamax(&nn, (doublereal *)dx, &incxx);
  if ( r < 1 ) {
    std::cerr << "modified_idamax returned an invalid index: " << r << std::endl;
    std::cerr << "It should return a value in the range [1, n] as it uses fortran indexing." << std::endl;
    throw std::runtime_error("modified_idamax returned an invalid index");
  }
  size_t retval = r - 1; // convert from fortran indexing to c++ indexing
  return retval;
}

void dgemm(char ta, char tb, size_t m, size_t n, size_t k,
           double alpha, const double * a, size_t lda,
                         const double * b, size_t ldb,
           double beta, double * c, size_t ldc) {
    integer   mm = m;
    integer   nn = n;
    integer   kk = k;
    integer ldaa = lda;
    integer ldbb = ldb;
    integer ldcc = ldc;
    doublereal alphaa = alpha;
    doublereal betaa = beta;
    modified_dgemm(&ta, &tb, &mm, &nn, &kk,
                   &alphaa, (doublereal *)a, &ldaa,
                            (doublereal *)b, &ldbb,
                    &betaa, (doublereal *)c, &ldcc);
}

void limit_threads(size_t nthreads) {
  // Do nothing, as this limited blas implementation does not use threads
}

void remove_thread_limit() {
  // Do nothing, as this limited blas implementation does not use threads
}

// The limited internal blas has no threading, so the serial versions just call the regular versions.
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