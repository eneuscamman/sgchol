#include <iostream>
#include <iomanip>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <numeric>
#include <algorithm>
#include <omp.h>
#include "../utilities.hpp"

void test_thread_start_stop() {

    // Test case 1: n = 22, nthread = 4
    {
        const size_t n = 22;
        size_t starts[4] = {0, 0, 0, 0};
        size_t   ends[4] = {0, 0, 0, 0};
        # pragma omp parallel num_threads(4)
        {
            const int tid = omp_get_thread_num();
            const int nthread = omp_get_num_threads();
            std::pair<size_t, size_t> result = sgchol::thread_start_stop(n, tid, nthread);
            starts[tid] = result.first;
            ends[tid]   = result.second;
        }
        assert(starts[0] == 0);
        assert(starts[1] == 6);
        assert(starts[2] == 12);
        assert(starts[3] == 17);
        assert(ends[0] == 6);
        assert(ends[1] == 12);
        assert(ends[2] == 17);
        assert(ends[3] == n);
    }

    // Test case 2: n = 15, nthread = 3
    {
        const size_t n = 15;
        const int nthread = 3;
        std::pair<size_t, size_t> result;
        result = sgchol::thread_start_stop(n, 0, nthread);
        assert(result.first == 0);
        assert(result.second == 5);
        result = sgchol::thread_start_stop(n, 1, nthread);
        assert(result.first == 5);
        assert(result.second == 10);
        result = sgchol::thread_start_stop(n, 2, nthread);
        assert(result.first == 10);
        assert(result.second == 15);
    }

    // Test case 3: n = 1, nthread = 2
    {
        const size_t n = 1;
        const int nthread = 2;
        std::pair<size_t, size_t> result;
        result = sgchol::thread_start_stop(n, 0, nthread);
        assert(result.first == 0);
        assert(result.second == 1);
        result = sgchol::thread_start_stop(n, 1, nthread);
        assert(result.first == 1);
        assert(result.second == 1);
    }

}

void test_threaded_argmax() {

    // Test case 1
    {
        std::cout << "starting test_threaded_argmax case 1" << std::endl;
        std::vector<int> vec = {1, 5, -3, 9, 2, 0, 4, 7, 8, 6, 3, 1, 2, 4, 5, 6, 7, 8, 1, -10, -13, 2, -3};
        omp_set_num_threads(8);
        bool use_at = true;
        size_t result = sgchol::threaded_argmax(vec, use_at);
        assert(result == 3);
        std::cout << "finished test_threaded_argmax case 1" << std::endl;
    }

    // Test case 2
    {
        std::cout << "starting test_threaded_argmax case 2" << std::endl;
        std::vector<double> vec = {-9.5, 1.1, 3.7, 2.9};
        omp_set_num_threads(7);
        bool use_at = true;
        size_t result = sgchol::threaded_argmax(vec, use_at);
        assert(result == 2);
        std::cout << "finished test_threaded_argmax case 2" << std::endl;
    }

    // Test case 3
    {
        std::cout << "starting test_threaded_argmax case 3" << std::endl;
        std::vector<size_t> vec = {100, 20, 30, 40, 50};
        omp_set_num_threads(1);
        bool use_at = false;
        size_t result = sgchol::threaded_argmax(vec, use_at);
        assert(result == 0);
        std::cout << "finished test_threaded_argmax case 3" << std::endl;
    }

    // Test case 4
    {
        std::cout << "starting test_threaded_argmax case 4" << std::endl;
        std::vector<float> vec = {10.0, 21.2, -3.1, -101.7, 51.4, 87.1, 2.0, 1.0, 3.0};
        omp_set_num_threads(3);
        bool use_at = false;
        size_t result = sgchol::threaded_argmax(vec, use_at);
        assert(result == 5);
        std::cout << "finished test_threaded_argmax case 4" << std::endl;
    }

    // test compound indexing of p <= q < n
    {
        size_t n = 5;
        for (size_t p = 0, x = 0; p < n; ++p) {
            for (size_t q = p; q < n; ++q, ++x) {
                const size_t c = sgchol::cmpd_p_le_q_lt_n(p, q, n);
                //std::cout << "p = " << p << ", q = " << q << ", n = " << n << ", x = " << x << ", c = " << c << std::endl;
                assert( c == x );
            }
        }
        n = 28;
        for (size_t p = 0, x = 0; p < n; ++p) {
            for (size_t q = p; q < n; ++q, ++x) {
                const size_t c = sgchol::cmpd_p_le_q_lt_n(p, q, n);
                //std::cout << "p = " << p << ", q = " << q << ", n = " << n << ", x = " << x << ", c = " << c << std::endl;
                assert( c == x );
            }
        }
        std::cout << "finished testing cmpd_p_le_q_lt_n" << std::endl;
    }

}

void test_thread_reduce() {

    // get the number of seconds since the epoch
    const long long sse = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();

    // set the random seed using the number of seconds since the epoch
    std::srand(sse % 100000000);

    // force the number of threads to be 4
    omp_set_dynamic(0);
    omp_set_num_threads(4);

    // set the reduction sizes we will test
    std::vector<size_t> sizes{1, 4, 5, 7, 14, 32, 96, 541};

    // test each reduction size
    for (size_t n : sizes) {

        // create a random vector of integers
        std::vector<int> v(n);
        for (size_t i = 0; i < n; i++) {
            v[i] = 1 + std::rand() % 100;
        }

        // get the right answer to check against
        const int correct = std::accumulate(v.begin(), v.end(), int(0));

        #pragma omp parallel
        {

            // Create a reduction object that adds two elements and overwrites the first with the result.
            auto adder = [](int & a, int b) { a += b; };

            // perform the reduction
            sgchol::thread_reduce(v, adder);

        }

        // check that the result is correct
        assert(v.at(0) == correct);

        std::cout << "n = " << std::setw(5) << n << "       reduction = " << std::setw(8) << v.at(0)
                                                    << ",     correct = " << std::setw(8) << correct << std::endl;

    }

}

int main() {

    test_thread_start_stop();
    test_threaded_argmax();
    test_thread_reduce();

    std::cout << "\nAll tests of the utilities passed!\n" << std::endl;

    return 0;

}