#include <utility>
#include <algorithm>
#include <iostream>
#include <exception>
#include <stdexcept>
#include <vector>
#include <numeric>
#include "utilities.hpp"
#include "median_of_medians.hpp"

namespace sgchol {

// NOTE: This commented out function is a flawed implementation of the median-of-medians-5 algorithm.
//       See the mm5_pivot_to_front function in median_of_medians.cpp instead.
///**
// * @brief Move the median-of-medians-5 pivot element to the start of the range.
// * 
// * This function uses the median-of-medians-5 to determine the pivot element,
// * The pivot element is chosen based on the median of medians algorithm.
// * 
// * @tparam T The type of elements in the vector.
// * @param x The vector to find the pivot element in.
// * @param s The starting index of the active region in the vector.
// * @param e The ending index of the active region in the vector.
// * 
// * @throws std::runtime_error if the end of the active region comes before the beginning of the active region.
// */
//template <typename T>
//void front_mom5_pivot(std::vector<T> & x, const size_t s, const size_t e) {
//    if ( e < s ) {
//        std::cerr << "Error: end of active region came before beginning of active region (e < s)" << std::endl;
//        throw std::runtime_error("Error: end of active region came before beginning of active region (e < s)");
//    }
//    const size_t n = e - s;
//    if (n <= 5) {
//        std::sort(x.begin() + s, x.begin() + e);
//        std::swap(x[s], x[s + n / 2]);
//        return;
//    }
//    for (size_t i = s; i < e; i += 5) {
//        size_t j = std::min(i + 5, e);
//        std::sort(x.begin() + i, x.begin() + j);
//        std::swap(x[s + (i - s) / 5], x[i + (j - i) / 2]);
//    }
//    front_mom5_pivot(x, s, s + (n + 4) / 5);
//}

} // end namespace sgchol

/**
 * @brief Rearranges the pairs in the input vector's active region such that the "small" ones go at the end.
 * 
 * The active region is defined by the range [ab,ae).
 * As many of the "smallest" elements as possible are positioned at the end of the active region
 * while keeping the sum of these "small" elements' magnitudes below the small-sum-residual ssr.
 * The function returns the number of "small" elements that are rearranged to the end.
 * 
 * WARNING: before calling this function, the signs of the magnitudes should already have been
 *          flipped so that the "small" elements appear "large".
 * 
 * The time complexity of this function is O(N) where N = ae - ab.
 * 
 * @param v The vector of pairs to rearrange.  Updated on exit.
 * @param ab The starting index of the active region in the vector.
 * @param ae The ending index of the active region in the vector.
 * @param m The object to use to determine element magnitudes.
 * 
 * @return The number of "small" elements that the rearrangement put at the end.
 */
size_t sgchol::smallest_to_end_with_sum_cap_detail(std::vector<std::pair<double,size_t> > & v, size_t ab, size_t ae, double ssr) {

    // nothing to do if we are given an empty range
    if (ae == ab) {
        return 0;
    }

    // problem if the end of the range comes before the beginning of the range
    if ( ae < ab ) {
        std::cerr << "Error: end of input range comes before beginning of input range" << std::endl;
        throw std::runtime_error("Error: end of input range comes before beginning of input range");
    }

    // get the number of elements we are dealing with
    const size_t n = ae - ab;

    // Repeatedly partition the active part of the vector into two parts
    // via the median-of-medians algorithm and determine if either part
    // is purely "small" elements.  After each partitioning,
    // shrink the active region and repeat until as many "small" elements
    // as possible have been moved to the end.
    // (Actually, stop a little early since we'll just sort the last few.)
    size_t nsmall = 0;
    while ( ae >= ab + 10 ) {

        // determine the pivot element and move it to the front using a median-of-medians algorithm
        sgchol::mm5::mm5_pivot_to_front(ae - ab, v.data() + ab);
        //front_mom5_pivot(v, ab, ae); // no longer using the flawed median-of-medians-5 implementation

        // partition the active part of the vector around the pivot element
        size_t i = ab;
        size_t j = ae - 1;
        size_t p = ab;
        while (j > i) {
            std::swap(v[i+1], v[j]);
            while (i+1 <= j && v[i+1] < v[p]) { i++; }
            std::swap(v[i], v[p]);
            p = i;
            while (j > i && v[j] > v[i]) { j--; }
        }
        
        // check for unmoved pivot element
        if ( p == ab ) {
            std::cerr << "Error: pivot element failed to move in smallest_to_end_with_sum_cap_detail" << std::endl;
            throw std::runtime_error("Error: pivot element failed to move in smallest_to_end_with_sum_cap_detail");
        }

        // check for runaway pivot element
        if ( p == ae ) {
            std::cerr << "Error: pivot element ended up at the end in smallest_to_end_with_sum_cap_detail" << std::endl;
            throw std::runtime_error("Error: pivot element ended up at the end in smallest_to_end_with_sum_cap_detail");
        }

        // Determine the sum of the "small" elements, in which we include the pivot.
        // Remember that the magnitudes are stored with a flipped sign, so we subtract them.
        typedef std::pair<double,size_t> spdst;
        const double s = std::accumulate(v.begin() + p, v.begin() + ae, double(0.0), [](double a, const spdst & b) { return a - b.first; });

        // if the small sum is below the cap, deduct their total from the remaining sum and shrink the active region to the large elements
        if ( s < ssr ) {
            ssr -= s;
            nsmall += ae - p;
            ae = p;
        
        // otherwise, we keep the large elements where they are and shrink the active region to the small elements
        } else {
            ab = p;
        }

    }

    // if we have a few elements left, deal with them
    if ( ae > ab ) {

        // first, sort the remaining elements
        std::sort(v.begin() + ab, v.begin() + ae);

        // next, discard the smallest elements until we cannot discard any more
        while ( ae > ab && ssr >= -v[ae-1].first ) {
            ssr += v[ae-1].first; // remember, we flipped the sign when setting up the work vector
            nsmall++;
            ae--;
        }

    // error if the end of the active region came before the beginning of the active region
    } else if ( ae < ab ) {
        std::cerr << "Error: end of active region came before beginning of active region (ae < ab)" << std::endl;
        throw std::runtime_error("Error: end of active region came before beginning of active region (ae < ab)");
    }

    // check for runaway small elements
    if ( nsmall > n ) {
        std::cerr << "Error: number of small elements exceeds the number of elements in smallest_to_end_with_sum_cap_detail" << std::endl;
        throw std::runtime_error("Error: number of small elements exceeds the number of elements in smallest_to_end_with_sum_cap_detail");
    }

    // return the number of "small" elements that the rearrangement put at the end
    return nsmall;

}
