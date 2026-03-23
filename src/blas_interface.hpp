#ifndef SGCHOLESKY_BLAS_INTERFACE_HPP
#define SGCHOLESKY_BLAS_INTERFACE_HPP

#include <cstdlib>

namespace sgchol {

    namespace blas {

        double ddot(size_t n, const double * dx, size_t incx, const double * dy, size_t incy);

        void dscal(size_t n, double da, double * dx, size_t incx);

        void daxpy(size_t n, double da, const double * dx, size_t incx, double * dy, size_t incy);

        void dswap(size_t n, double * dx, size_t incx, double * dy, size_t incy);

        size_t idamax(size_t n, const double * dx, size_t incx);

        void dgemm(char ta, char tb, size_t m, size_t n, size_t k,
                   double alpha, const double * a, size_t lda,
                                 const double * b, size_t ldb,
                   double beta, double * c, size_t ldc);

        void limit_threads(size_t nthreads);
        void remove_thread_limit();

        namespace ser { // serial versions

            double ddot(size_t n, const double * dx, size_t incx, const double * dy, size_t incy);

            void dscal(size_t n, double da, double * dx, size_t incx);

            void daxpy(size_t n, double da, const double * dx, size_t incx, double * dy, size_t incy);

            void dswap(size_t n, double * dx, size_t incx, double * dy, size_t incy);

            size_t idamax(size_t n, const double * dx, size_t incx);

            void dgemm(char ta, char tb, size_t m, size_t n, size_t k,
                       double alpha, const double * a, size_t lda,
                                     const double * b, size_t ldb,
                       double beta, double * c, size_t ldc);

        } // end namespace ser

    } // end namespace blas

} // end namespace sgchol

#endif