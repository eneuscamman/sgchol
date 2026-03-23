#include <iostream>
#include <iomanip>
#include <string>
#include <exception>
#include <stdexcept>
#include <omp.h>

#include "utilities.hpp"

namespace sgchol {

/**
 * @brief A simple barrier function for synchronizing threads.
 */
void thread_barrier() {
    #pragma omp barrier
}

/**
 * @brief Get the thread number (thread id) of the calling thread.
 * @return The thread number (thread id) of the calling thread.
 */
int get_thread_num() {
    return omp_get_thread_num();
}

/**
 * @brief Get the total number of threads in the current parallel region.
 * @return The total number of threads in the current parallel region.
 */
int get_num_threads() {
    return omp_get_num_threads();
}

/**
 * @brief Calculates the start and stop indices for a thread given the total number tasks and the number of threads.
 * 
 * @param n The number of tasks to split between the threads.
 * @param tid This thread's thread ID.
 * @param nthread The total number of threads.
 * @return The start and stop indices for this thread.
 * @throws std::runtime_error if the thread ID or the number of threads is invalid.
 */
std::pair<size_t, size_t> thread_start_stop(const size_t n, const int tid, const int nthread) {
    if (tid < 0) {
        std::cerr << tid << "is not a valid thread ID in thread_start_stop" << std::endl;
        throw std::runtime_error("Invalid thread ID");
    } else if (nthread < 1) {
        std::cerr << "nthread should be >= 1 in thread_start_stop but was " << nthread << std::endl;
        throw std::runtime_error("Invalid number of threads");
    } else if (tid >= nthread) {
        std::cerr << "tid should be < nthread in thread_start_stop but tid = " << tid << " and nthread = " << nthread << std::endl;
        throw std::runtime_error("thread ID was too high");
    }
    const size_t threadID = tid;
    const size_t totalThreads = nthread;
    const size_t chunkSize = n / totalThreads;
    const size_t extras = n % totalThreads;
    if ( chunkSize * totalThreads + extras != n ) {
        std::cerr << "chunkSize * totalThreads + extras != n in thread_start_stop" << std::endl;
        throw std::runtime_error("Invalid total");
    }
    size_t start, end;
    if (threadID < extras) {
        start = threadID * (chunkSize + 1);
        end = start + chunkSize + 1;
    } else {
        start = extras * (chunkSize + 1) + (threadID - extras) * chunkSize;
        end = start + chunkSize;
    }
    if ( threadID + 1 == totalThreads && end != n ) {
        std::cerr << "threadID + 1 == totalThreads && end != n in thread_start_stop" << std::endl;
        throw std::runtime_error("Invalid end");
    }
    return std::make_pair(start, end);
}

/**
 * @brief Determines the maximum number of threads that can be used to process a given number of tasks,
 *        ensuring that each thread has at least a minimum amount of work.
 * 
 *  Can be used in omp pragmas to ensure each thread has enough work, e.g.:
 *
 *  const int max_threads = sgchol::max_threads_with_min_work(...);
 *  #pragma omp parallel for num_threads(max_threads) schedule(static)
 *  for (size_t i = 0; i < ...; i++) {
 *     ...
 *  }
 * 
 * @param nthread The total number of threads available.
 * @param ntasks The total number of tasks to be processed.
 * @param mtpt The minimum tasks per thread.
 * @return The maximum number of threads that can be used.
 */
size_t max_threads_with_min_work(const int nthread, const size_t ntasks, const size_t mtpt) {
    if (nthread < 1) {
        std::cerr << "nthread must be at least 1 in max_threads_with_min_work" << std::endl;
        throw std::runtime_error("Invalid nthread in max_threads_with_min_work");
    }
    if (mtpt == 0) // no restriction on minimum tasks per thread, so use all available threads
        return static_cast<size_t>(nthread);
    size_t max_threads = ntasks / mtpt;
    //if (ntasks % mtpt != 0)
    //    max_threads += 1;
    if (max_threads > static_cast<size_t>(nthread))
        max_threads = nthread;
    if (max_threads == 0)
        max_threads = 1;
    return max_threads;
}

/**
 * @brief Finds the position of the largest element in a vector.
 * 
 * This function takes a vector of values and returns the position of the largest element in the vector.
 * 
 * @param vec The vector to search.
 * @param use_at Flag indicating whether to use the at() function for element access. If true, at() is used; otherwise, operator[] is used.
 * @return The position of the largest element in the vector.
 * @throws std::runtime_error if the vector is empty
 */
template <typename T> size_t threaded_argmax_detail(const std::vector<T> & vec, const bool use_at) {

    if (vec.empty()) {
        std::cerr << "Vector is empty in threaded_argmax_detail" << std::endl;
        throw std::runtime_error("Empty vector");
    }

    size_t maxPos = 0;
    T maxVal = vec[0];
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthread = omp_get_num_threads();
        auto start_stop = thread_start_stop(vec.size(), tid, nthread);
        size_t localMaxPos = 0;
        T localMaxVal = vec[0];

        //#pragma omp critical
        //{
        //    std::cout << "tid = " << tid << " start = " << start_stop.first << " stop = " << start_stop.second << std::endl;
        //}

        if (use_at) {
            for (size_t i = start_stop.first; i < start_stop.second; i++) {
                if (vec.at(i) > localMaxVal) {
                    localMaxVal = vec.at(i);
                    localMaxPos = i;
                }
            }
        } else {
            for (size_t i = start_stop.first; i < start_stop.second; i++) {
                if (vec[i] > localMaxVal) {
                    localMaxVal = vec[i];
                    localMaxPos = i;
                }
            }
        }

        #pragma omp critical
        {
            if (localMaxVal > maxVal) {
                maxVal = localMaxVal;
                maxPos = localMaxPos;
            }
        }
    }

    return maxPos;
}

size_t threaded_argmax(const std::vector<float> & vec, const bool use_at) {
    return threaded_argmax_detail(vec, use_at);
}

size_t threaded_argmax(const std::vector<double> & vec, const bool use_at) {
    return threaded_argmax_detail(vec, use_at);
}

size_t threaded_argmax(const std::vector<long double> & vec, const bool use_at) {
    return threaded_argmax_detail(vec, use_at);
}

size_t threaded_argmax(const std::vector<int> & vec, const bool use_at) {
    return threaded_argmax_detail(vec, use_at);
}

size_t threaded_argmax(const std::vector<short> & vec, const bool use_at) {
    return threaded_argmax_detail(vec, use_at);
}

size_t threaded_argmax(const std::vector<long> & vec, const bool use_at) {
    return threaded_argmax_detail(vec, use_at);
}

size_t threaded_argmax(const std::vector<long long> & vec, const bool use_at) {
    return threaded_argmax_detail(vec, use_at);
}

size_t threaded_argmax(const std::vector<unsigned int> & vec, const bool use_at) {
    return threaded_argmax_detail(vec, use_at);
}

size_t threaded_argmax(const std::vector<unsigned short> & vec, const bool use_at) {
    return threaded_argmax_detail(vec, use_at);
}

size_t threaded_argmax(const std::vector<unsigned long> & vec, const bool use_at) {
    return threaded_argmax_detail(vec, use_at);
}

size_t threaded_argmax(const std::vector<unsigned long long> & vec, const bool use_at) {
    return threaded_argmax_detail(vec, use_at);
}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// note that the size_t version is not needed because the size_t should be one of the unsigned integer types above
//
//size_t threaded_argmax(const std::vector<size_t> & vec, const bool use_at) {
//    return threaded_argmax_detail(vec, use_at);
//}
//
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////

} // end namespace sgchol