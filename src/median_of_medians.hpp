#ifndef SGCHOLESKY_MEDIAN_OF_MEDIANS_HPP
#define SGCHOLESKY_MEDIAN_OF_MEDIANS_HPP

#include <cstdlib>
#include <utility>

namespace sgchol {
namespace mm5 {

template <class T> void mm5_pivot_to_front(const size_t n, T * v);
template <class T> void kth_smallest_to_front(const size_t n, const size_t k, T * v);
template <class T> std::pair<size_t,size_t> partition_on_pivot(const size_t n, const size_t pivpov, T * v);

} // end namespace mm5
} // end namespace sgchol

#endif