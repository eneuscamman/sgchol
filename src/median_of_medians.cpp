#include <algorithm>
#include <iostream>
#include <exception>
#include <stdexcept>

#include "median_of_medians.hpp"

namespace sgchol {

// Namespace for median-of-medians-5 and related methods
namespace mm5 {

/**
 * @brief Partitions a vector around a pivot element.
 * 
 * On exit, the vector is arranged such that:
 *  1. All elements less than the pivot come first (in no particular order).
 *  2. All elements equal to the pivot come next.
 *  3. All elements greater than the pivot come last (in no particular order).
 * The return value is a pair (x,y) where:
 *  - x is the index of the first element equal to the pivot.
 *  - y is the index of the first element greater than the pivot (n if no such element exists).
 * This function executes in linear time (i.e. it requires a number of operations that is asymptotically linear in n).
 *
 * @param n The number of elements in the vector.
 * @param pivpov The index of the pivot element in the vector.
 * @param v The vector to partition.
 * @return pair telling the index of the first element equal to the pivot and the index of the first element greater than the pivot.
 */
template <typename T>
std::pair<size_t,size_t> partition_on_pivot(const size_t n, const size_t pivpov, T * v) {

    // ensure pivpov is a valid index
    if (pivpov >= n) {
        std::cerr << "pivpov = " << pivpov << " is not a valid index for n = " << n << " in partition_on_pivot" << std::endl;
        throw std::runtime_error("Invalid pivot index in partition_on_pivot");
    }

    // nothing to do if n is 0 or 1
    if (n < 2) {
        return {0,n};
    }

    // first, move the pivot to the end
    std::swap(v[pivpov], v[n - 1]);

    // next, go through the elements and move all smaller than the pivot to the front
    size_t i = 0;
    for (size_t j = 0; j < n - 1; ++j)
        if (v[j] < v[n - 1])
            std::swap(v[i++], v[j]);

    // initialize the result so its first element is the index of the first element equal to the pivot
    std::pair<size_t, size_t> result{i, n};

    // now, move all elements equal to the pivot to the middle
    for (size_t j = i; j < n; ++j)
        if (v[j] == v[n - 1])
            std::swap(v[i++], v[j]);

    // update the result to tell the position of the first element greater than the pivot
    result.second = i;

    // return the result
    return result;

}

/**
 * @brief Finds the k-th smallest element in a vector and moves it to the front (other rearrangements may also occur).
 * 
 * This function executes in linear time (i.e. it requires a number of operations that is asymptotically linear in n).
 * 
 * @param n The number of elements in the vector.
 * @param k The index of the element to move to the front (i.e., k=0 means the smallest element, k=1 the next smallest, etc).
 * @param v The vector.
 */
template <typename T>
void kth_smallest_to_front(const size_t n, const size_t k, T * v) {

    // ensure n and k are valid
    if (n == 0) {
        std::cerr << "n = " << n << " is not a valid size in kth_smallest_to_front" << std::endl;
        throw std::runtime_error("Invalid size in kth_smallest_to_front");
    }
    if (k >= n) {
        std::cerr << "k = " << k << " is not a valid index for n = " << n << " in kth_smallest_to_front" << std::endl;
        throw std::runtime_error("Invalid k index in kth_smallest_to_front");
    }

    // if the vector is short enough, just sort it, do the swap, and return
    if (n < 10) {
        std::sort(v, v + n);
        std::swap(v[0], v[k]);
        return;
    }

    // Otherwise, find a pivot element that will guarantee the list can be partitioned into two
    // sub-lists, the shorter of which has at least ~30% of the elements.
    // Move that pivot to the front of the vector.
    mm5_pivot_to_front(n, v);

    // Partition the vector around the pivot.
    std::pair<size_t,size_t> partition_result = partition_on_pivot(n, 0, v);
    
    // get the number of elements less than, equal to, and greater than the pivot
    const size_t nlt = partition_result.first; // number of elements less than the pivot
    const size_t neq = partition_result.second - nlt; // number of elements equal to the pivot
    const size_t ngt = n - neq - nlt; // number of elements greater than the pivot

    // if the element we want is less than the pivot, we recurse on those elements
    if (k < nlt) {
        kth_smallest_to_front(nlt, k, v);
        return;
    }

    // if the element we want is among those equal to the pivot, we just swap it to the front
    if (k < nlt + neq) {
        std::swap(v[0], v[k]);
        return;
    }

    // otherwise, we recurse on the elements greater than the pivot and then swap the desired element to the front
    kth_smallest_to_front(ngt, k - (nlt + neq), v + (nlt + neq));
    std::swap(v[0], v[nlt + neq]);

}

/**
 * @brief Finds a vector's median-of-medians-5 pivot and reorders so that it is at the front (other rearrangements may occur as well).
 * 
 * This function uses the median-of-medians-5 algorithm to find a pivot that guarantees that, if the
 * vector were partitioned around it, the two resulting sub-lists would each have at least ~30% of the elements.
 * This function executes in linear time (i.e. it requires a number of operations that is asymptotically linear in n).
 * 
 * @param n The number of elements in the vector.
 * @param v The vector.
 */
template <typename T>
void mm5_pivot_to_front(const size_t n, T * v) {

    // ensure n is valid
    if (n == 0) {
        std::cerr << "n = " << n << " is not a valid size in mm5_pivot_to_front" << std::endl;
        throw std::runtime_error("Invalid size in mm5_pivot_to_front");
    }

    // if the vector is short enough, just sort it and then move the middle element to the front
    if (n < 10) {
        std::sort(v, v + n);
        std::swap(v[n / 2], v[0]);
        return;
    }

    // otherwise, start by finding the medians of each group of 5 elements and putting them in the front
    size_t i = 0;
    for (size_t j = 0; j < n; j += 5) {
        size_t jj = std::min(j + 5, n);
        std::sort(v + j, v + jj);
        std::swap(v[i++], v[j + (jj - j) / 2]);
    }

    // Find the median of these medians and move it to the front.
    // Thanks to the median-of-medians-5 algorithm, this will be a pivot that can be used to
    // partition the vector into two sub-lists that each have at least ~30% of the elements.
    kth_smallest_to_front(i, i / 2, v);

}

// macro used to explicitly instantiate the functions for various types
#define INSTANTIATOR(T) \
    template std::pair<size_t,size_t> partition_on_pivot<T>(const size_t n, const size_t pivpov, T * v); \
    template void kth_smallest_to_front<T>(const size_t n, const size_t k, T * v); \
    template void mm5_pivot_to_front<T>(const size_t n, T * v);

// Some typedefs to help with instantiation, because putting a comma in
// the macro would make it think there's a second argument.
typedef std::pair<double,int> PairDoubleInt;
typedef std::pair<double,long> PairDoubleLong;
typedef std::pair<double,size_t> PairDoubleSizet;

// explicitly instantiate the functions for various types
INSTANTIATOR(char)
INSTANTIATOR(unsigned char)
INSTANTIATOR(signed char)
INSTANTIATOR(wchar_t)
INSTANTIATOR(char16_t)
INSTANTIATOR(char32_t)
INSTANTIATOR(short)
INSTANTIATOR(unsigned short)
INSTANTIATOR(int)
INSTANTIATOR(unsigned int)
INSTANTIATOR(long)
INSTANTIATOR(unsigned long)
INSTANTIATOR(long long)
INSTANTIATOR(unsigned long long)
INSTANTIATOR(float)
INSTANTIATOR(double)
INSTANTIATOR(PairDoubleInt)
INSTANTIATOR(PairDoubleLong)
INSTANTIATOR(PairDoubleSizet)
//INSTANTIATOR(size_t) // this should already be handled as one of the integer types above

}  // end namespace mm5

}  // end namespace sgchol