#include <iostream>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <vector>
#include "../blas_interface.hpp"

void test_blas() {

    // ddot test 1
    {
        double x[] = {1,  2, 3, 4, 6.4};
        double y[] = {1, -2, 3, 7, 1.5};
        double result = sgchol::blas::ddot(5, x, 1, y, 1);
        assert( std::abs(result - 43.6) < 1.0e-12 );
        result = sgchol::blas::ser::ddot(5, x, 1, y, 1);
        assert( std::abs(result - 43.6) < 1.0e-12 );
    }

    // ddot test 2
    {
        double x[] = {1, 2,  3, 4, 6.4, 8};
        double y[] = {1, 2, -3, 7};
        size_t n = 2;
        size_t incx = 3;
        size_t incy = 2;
        double result = sgchol::blas::ddot(n, x, incx, y, incy);
        assert( std::abs(result + 11.0) < 1.0e-12 );
        result = sgchol::blas::ser::ddot(n, x, incx, y, incy);
        assert( std::abs(result + 11.0) < 1.0e-12 );
    }

    // ddot test 3
    {
        double x[] = {1, 2, 3, 4, -8};
        double y[] = {0, 2, 3, 4, 2.5};
        int n = 3;
        int incx = 2;
        int incy = 2;
        double result = sgchol::blas::ddot(n, x, incx, y, incy);
        assert( std::abs(result + 11.0) < 1.0e-12 );
        result = sgchol::blas::ser::ddot(n, x, incx, y, incy);
        assert( std::abs(result + 11.0) < 1.0e-12 );
    }

    // ddot test 4
    {
        double x[] = {1, 2, 3, 4, -8};
        double y[] = {0, 2, 3, 4, 2.5};
        int n = 0;
        int incx = 2;
        int incy = 2;
        double result = sgchol::blas::ddot(n, x, incx, y, incy);
        assert( std::abs(result - 0.0) < 1.0e-12 );
        result = sgchol::blas::ser::ddot(n, x, incx, y, incy);
        assert( std::abs(result - 0.0) < 1.0e-12 );
    }

    std::cout << "Tests of  ddot passed!" << std::endl;

    // dscal test 1
    {
        double x[] = {1, 2, -3, 4};
        double y[] = {1, 2, -3, 4};
        int n = 4;
        sgchol::blas::dscal(n, 0.25, x, 1);
        sgchol::blas::ser::dscal(n, 0.25, y, 1);
        double expected[] = {0.25, 0.5, -0.75, 1.0};
        assert(std::abs(x[0] - expected[0]) < 1.0e-12);
        assert(std::abs(x[1] - expected[1]) < 1.0e-12);
        assert(std::abs(x[2] - expected[2]) < 1.0e-12);
        assert(std::abs(x[3] - expected[3]) < 1.0e-12);
        assert(std::abs(y[0] - expected[0]) < 1.0e-12);
        assert(std::abs(y[1] - expected[1]) < 1.0e-12);
        assert(std::abs(y[2] - expected[2]) < 1.0e-12);
        assert(std::abs(y[3] - expected[3]) < 1.0e-12);
    }

    // dscal test 2
    {
        double x[] = {1, 2, -3, 4, 5, 8};
        double y[] = {1, 2, -3, 4, 5, 8};
        int n = 6;
        sgchol::blas::dscal(n, 0.25, x, 1);
        sgchol::blas::ser::dscal(n, 0.25, y, 1);
        double expected[] = {0.25, 0.5, -0.75, 1.0, 1.25, 2.0};
        assert(std::abs(x[0] - expected[0]) < 1.0e-12);
        assert(std::abs(x[1] - expected[1]) < 1.0e-12);
        assert(std::abs(x[2] - expected[2]) < 1.0e-12);
        assert(std::abs(x[3] - expected[3]) < 1.0e-12);
        assert(std::abs(x[4] - expected[4]) < 1.0e-12);
        assert(std::abs(x[5] - expected[5]) < 1.0e-12);
        assert(std::abs(y[0] - expected[0]) < 1.0e-12);
        assert(std::abs(y[1] - expected[1]) < 1.0e-12);
        assert(std::abs(y[2] - expected[2]) < 1.0e-12);
        assert(std::abs(y[3] - expected[3]) < 1.0e-12);
        assert(std::abs(y[4] - expected[4]) < 1.0e-12);
        assert(std::abs(y[5] - expected[5]) < 1.0e-12);
    }

    // dscal test 3
    {
        double x[] = {1, 2, -3, 4, 5, 8};
        double y[] = {1, 2, -3, 4, 5, 8};
        int n = 3;
        sgchol::blas::dscal(n, 0.25, x, 2);
        sgchol::blas::ser::dscal(n, 0.25, y, 2);
        double expected[] = {0.25, 2, -0.75, 4, 1.25, 8.0};
        assert(std::abs(x[0] - expected[0]) < 1.0e-12);
        assert(std::abs(x[1] - expected[1]) < 1.0e-12);
        assert(std::abs(x[2] - expected[2]) < 1.0e-12);
        assert(std::abs(x[3] - expected[3]) < 1.0e-12);
        assert(std::abs(x[4] - expected[4]) < 1.0e-12);
        assert(std::abs(x[5] - expected[5]) < 1.0e-12);
        assert(std::abs(y[0] - expected[0]) < 1.0e-12);
        assert(std::abs(y[1] - expected[1]) < 1.0e-12);
        assert(std::abs(y[2] - expected[2]) < 1.0e-12);
        assert(std::abs(y[3] - expected[3]) < 1.0e-12);
        assert(std::abs(y[4] - expected[4]) < 1.0e-12);
        assert(std::abs(y[5] - expected[5]) < 1.0e-12);
    }

    std::cout << "Tests of dscal passed!" << std::endl;

    // dgemm test 1
    {
        double A[] = {1, 2, 3, 4};
        double B[] = {1, 2, 3, 4, 5, 6};
        double C[] = {1, 1, 1, 0, 0, 0};
        double D[] = {1, 1, 1, 0, 0, 0};
        int m = 2;
        int n = 3;
        int k = 2;
        double alpha = 1.0;
        double beta = 0.0;
        sgchol::blas::dgemm('N', 'N', m, n, k, alpha, A, m, B, k, beta, C, m);
        sgchol::blas::ser::dgemm('N', 'N', m, n, k, alpha, A, m, B, k, beta, D, m);
        double expected[] = {7, 10, 15, 22, 23, 34};
        assert(std::abs(C[0] - expected[0]) < 1.0e-12);
        assert(std::abs(C[1] - expected[1]) < 1.0e-12);
        assert(std::abs(C[2] - expected[2]) < 1.0e-12);
        assert(std::abs(C[3] - expected[3]) < 1.0e-12);
        assert(std::abs(C[4] - expected[4]) < 1.0e-12);
        assert(std::abs(C[5] - expected[5]) < 1.0e-12);
        assert(std::abs(D[0] - expected[0]) < 1.0e-12);
        assert(std::abs(D[1] - expected[1]) < 1.0e-12);
        assert(std::abs(D[2] - expected[2]) < 1.0e-12);
        assert(std::abs(D[3] - expected[3]) < 1.0e-12);
        assert(std::abs(D[4] - expected[4]) < 1.0e-12);
        assert(std::abs(D[5] - expected[5]) < 1.0e-12);
    }

    // dgemm test 2
    {
        double A[] = {0, 1, 2, 3, 0, 4, 5, 8};
        double B[] = {1, 3, 2, 4};
        double C[] = {1, 2, 3, 4, 5, 6};
        double D[] = {1, 2, 3, 4, 5, 6};
        int m = 3;
        int n = 2;
        int k = 2;
        double alpha = 2.0;
        double beta = 0.5;
        sgchol::blas::dgemm('n', 't', m, n, k, alpha, A+1, 4, B, k, beta, C, m);
        sgchol::blas::ser::dgemm('n', 't', m, n, k, alpha, A+1, 4, B, k, beta, D, m);
        double expected[] = {18.5, 25, 39.5, 40, 54.5, 85};
        assert(std::abs(C[0] - expected[0]) < 1.0e-12);
        assert(std::abs(C[1] - expected[1]) < 1.0e-12);
        assert(std::abs(C[2] - expected[2]) < 1.0e-12);
        assert(std::abs(C[3] - expected[3]) < 1.0e-12);
        assert(std::abs(C[4] - expected[4]) < 1.0e-12);
        assert(std::abs(C[5] - expected[5]) < 1.0e-12);
        assert(std::abs(D[0] - expected[0]) < 1.0e-12);
        assert(std::abs(D[1] - expected[1]) < 1.0e-12);
        assert(std::abs(D[2] - expected[2]) < 1.0e-12);
        assert(std::abs(D[3] - expected[3]) < 1.0e-12);
        assert(std::abs(D[4] - expected[4]) < 1.0e-12);
        assert(std::abs(D[5] - expected[5]) < 1.0e-12);
    }

    // big dgemm test
    {
        size_t m = 317;
        size_t n = 53;
        size_t k = 48;
        std::vector<double> avec(m*k, 0.0);
        std::vector<double> bvec(k*n, 0.0);
        std::vector<double> cvec(m*n, 0.0);
        std::srand(28347);
        for (size_t i = 0; i < avec.size(); i++)
          avec.at(i) = 1.0 - 1.5 * double(std::rand()) / double(RAND_MAX);
        for (size_t i = 0; i < bvec.size(); i++)
          bvec.at(i) = 2.0 - 4.7 * double(std::rand()) / double(RAND_MAX);
        for (size_t i = 0; i < cvec.size(); i++)
          cvec.at(i) = 4.0 - 1.2 * double(std::rand()) / double(RAND_MAX);
        std::vector<double> dvec(cvec);
        std::vector<double> cvec_saved(cvec);
        double alpha = 3.0812;
        double beta = 0.17731;
        sgchol::blas::dgemm('n', 'n', m, n, k, alpha, avec.data(), m, bvec.data(), k, beta, cvec.data(), m);
        sgchol::blas::ser::dgemm('n', 'n', m, n, k, alpha, avec.data(), m, bvec.data(), k, beta, dvec.data(), m);
        for (size_t i = 0; i < m; i++) {
          for (size_t j = 0; j < n; j++) {
            double val = beta * cvec_saved[i+j*m];
            for (size_t x = 0; x < k; x++)
              val += alpha * avec[i+x*m] * bvec[x+k*j];
            assert( std::abs( cvec[i+j*m] - val ) < 1.0e-12 );
            assert( std::abs( dvec[i+j*m] - val ) < 1.0e-12 );
          }
        }
    }

    std::cout << "Tests of dgemm passed!" << std::endl;

    // daxpy test 1
    {
        double x[] = {1, 2, 3, 4, 5, 6};
        double y[] = {0, 1, 2, 3, 7, 2};
        double z[] = {0, 1, 2, 3, 7, 2};
        int n = 6;
        double alpha = 2.0;
        int incx = 1;
        int incy = 1;
        sgchol::blas::daxpy(n, alpha, x, incx, y, incy);
        sgchol::blas::ser::daxpy(n, alpha, x, incx, z, incy);
        double expected[] = {2, 5, 8, 11, 17, 14};
        assert(std::abs(y[0] - expected[0]) < 1.0e-12);
        assert(std::abs(y[1] - expected[1]) < 1.0e-12);
        assert(std::abs(y[2] - expected[2]) < 1.0e-12);
        assert(std::abs(y[3] - expected[3]) < 1.0e-12);
        assert(std::abs(y[4] - expected[4]) < 1.0e-12);
        assert(std::abs(y[5] - expected[5]) < 1.0e-12);
        assert(std::abs(z[0] - expected[0]) < 1.0e-12);
        assert(std::abs(z[1] - expected[1]) < 1.0e-12);
        assert(std::abs(z[2] - expected[2]) < 1.0e-12);
        assert(std::abs(z[3] - expected[3]) < 1.0e-12);
        assert(std::abs(z[4] - expected[4]) < 1.0e-12);
        assert(std::abs(z[5] - expected[5]) < 1.0e-12);
    }

    // daxpy test 2
    {
        double x[] = {1, 2, 3, 4};
        double y[] = {0, 1, 5, 3};
        double z[] = {0, 1, 5, 3};
        int n = 2;
        double alpha = -0.5;
        int incx = 2;
        int incy = 2;
        sgchol::blas::daxpy(n, alpha, x, incx, y, incy);
        sgchol::blas::ser::daxpy(n, alpha, x, incx, z, incy);
        double expected[] = {-0.5, 1, 3.5, 3};
        assert(std::abs(y[0] - expected[0]) < 1.0e-12);
        assert(std::abs(y[1] - expected[1]) < 1.0e-12);
        assert(std::abs(y[2] - expected[2]) < 1.0e-12);
        assert(std::abs(y[3] - expected[3]) < 1.0e-12);
        assert(std::abs(z[0] - expected[0]) < 1.0e-12);
        assert(std::abs(z[1] - expected[1]) < 1.0e-12);
        assert(std::abs(z[2] - expected[2]) < 1.0e-12);
        assert(std::abs(z[3] - expected[3]) < 1.0e-12);
    }

    // daxpy test 3
    {
        double x[] = {1, 2, 3, 4, 5, 6, 7, 8, 2};
        double y[] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
        double z[] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
        int n = 3;
        double alpha = 0.25;
        int incx = 3;
        int incy = 2;
        sgchol::blas::daxpy(n, alpha, x, incx, y, incy);
        sgchol::blas::ser::daxpy(n, alpha, x, incx, z, incy);
        double expected[] = {0.25, 1, 3, 3, 5.75, 5, 6, 7, 8};
        assert(std::abs(y[0] - expected[0]) < 1.0e-12);
        assert(std::abs(y[1] - expected[1]) < 1.0e-12);
        assert(std::abs(y[2] - expected[2]) < 1.0e-12);
        assert(std::abs(y[3] - expected[3]) < 1.0e-12);
        assert(std::abs(y[4] - expected[4]) < 1.0e-12);
        assert(std::abs(y[5] - expected[5]) < 1.0e-12);
        assert(std::abs(y[6] - expected[6]) < 1.0e-12);
        assert(std::abs(y[7] - expected[7]) < 1.0e-12);
        assert(std::abs(y[8] - expected[8]) < 1.0e-12);
        assert(std::abs(z[0] - expected[0]) < 1.0e-12);
        assert(std::abs(z[1] - expected[1]) < 1.0e-12);
        assert(std::abs(z[2] - expected[2]) < 1.0e-12);
        assert(std::abs(z[3] - expected[3]) < 1.0e-12);
        assert(std::abs(z[4] - expected[4]) < 1.0e-12);
        assert(std::abs(z[5] - expected[5]) < 1.0e-12);
        assert(std::abs(z[6] - expected[6]) < 1.0e-12);
        assert(std::abs(z[7] - expected[7]) < 1.0e-12);
        assert(std::abs(z[8] - expected[8]) < 1.0e-12);
    }

    std::cout << "Tests of daxpy passed!" << std::endl;

    // dswap test
    {
        double x[] = {1, 2, 3, 4, 5, 6};
        double y[] = {7, 8, 9, 10, 11, 12};
        double a[] = {7, 8, 9, 10, 11, 12};
        double b[] = {1, 2, 3, 4, 5, 6};
        int n = 6;
        sgchol::blas::dswap(n, x, 1, y, 1);
        sgchol::blas::ser::dswap(n/2, a, 2, b, 2);
        assert(std::abs(x[0] - 7.0) < 1.0e-12);
        assert(std::abs(x[1] - 8.0) < 1.0e-12);
        assert(std::abs(x[2] - 9.0) < 1.0e-12);
        assert(std::abs(x[3] - 10.0) < 1.0e-12);
        assert(std::abs(x[4] - 11.0) < 1.0e-12);
        assert(std::abs(x[5] - 12.0) < 1.0e-12);
        assert(std::abs(y[0] - 1.0) < 1.0e-12);
        assert(std::abs(y[1] - 2.0) < 1.0e-12);
        assert(std::abs(y[2] - 3.0) < 1.0e-12);
        assert(std::abs(y[3] - 4.0) < 1.0e-12);
        assert(std::abs(y[4] - 5.0) < 1.0e-12);
        assert(std::abs(y[5] - 6.0) < 1.0e-12);
        assert(std::abs(a[0] - 1.0) < 1.0e-12);
        assert(std::abs(a[1] - 8.0) < 1.0e-12);
        assert(std::abs(a[2] - 3.0) < 1.0e-12);
        assert(std::abs(a[3] - 10.0) < 1.0e-12);
        assert(std::abs(a[4] - 5.0) < 1.0e-12);
        assert(std::abs(a[5] - 12.0) < 1.0e-12);
        assert(std::abs(b[0] - 7.0) < 1.0e-12);
        assert(std::abs(b[1] - 2.0) < 1.0e-12);
        assert(std::abs(b[2] - 9.0) < 1.0e-12);
        assert(std::abs(b[3] - 4.0) < 1.0e-12);
        assert(std::abs(b[4] - 11.0) < 1.0e-12);
        assert(std::abs(b[5] - 6.0) < 1.0e-12);
    }

    std::cout << "Tests of dswap passed!" << std::endl;

    // idamax test
    {
        double x[] = {-1, 3, 0, -7, 5, 2};
        int n = 6;
        const size_t result = sgchol::blas::idamax(n, x, 1);
        const size_t ser_result = sgchol::blas::ser::idamax(n/2, x, 2);
        assert(result == 3);
        assert(ser_result == 2);
    }

    std::cout << "Tests of idamax passed!" << std::endl;

}

int main() {

    test_blas();

    std::cout << "All tests of the the BLAS library passed!" << std::endl;

    return 0;
}
