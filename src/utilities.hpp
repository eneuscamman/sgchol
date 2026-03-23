#ifndef SGCHOLESKY_UTILITIES_HPP
#define SGCHOLESKY_UTILITIES_HPP

#include <utility>
#include <string>
#include <vector>
#include <cstdlib>
#include <algorithm>
#include <iostream>
#include <exception>
#include <stdexcept>

namespace sgchol {

  std::pair<size_t, size_t> thread_start_stop(const size_t n, const int tid, const int nthread);
  size_t threaded_argmax(const std::vector<float> & vec, const bool use_at = false);
  size_t threaded_argmax(const std::vector<double> & vec, const bool use_at = false);
  size_t threaded_argmax(const std::vector<long double> & vec, const bool use_at = false);
  size_t threaded_argmax(const std::vector<int> & vec, const bool use_at = false);
  size_t threaded_argmax(const std::vector<short> & vec, const bool use_at = false);
  size_t threaded_argmax(const std::vector<long> & vec, const bool use_at = false);
  size_t threaded_argmax(const std::vector<long long> & vec, const bool use_at = false);
  size_t threaded_argmax(const std::vector<unsigned int> & vec, const bool use_at = false);
  size_t threaded_argmax(const std::vector<unsigned short> & vec, const bool use_at = false);
  size_t threaded_argmax(const std::vector<unsigned long> & vec, const bool use_at = false);
  size_t threaded_argmax(const std::vector<unsigned long long> & vec, const bool use_at = false);
  //size_t threaded_argmax(const std::vector<size_t> & vec, const bool use_at = false);

  size_t max_threads_with_min_work(const int nthread, const size_t ntasks, const size_t mtpt);

  /**
   * @brief Returns a compound index for (p,q) when the ranges are 0 <= p <= q < n.
   * @param p The 1st index. Must be greater than or equal to 0 and less than or equal to q.
   * @param q The 2nd index. Must be greater than or equal to p and less than n.
   * @param n The top end of the range. Must be greater than 0.
   * @return The compound index.
   */
  inline size_t cmpd_p_le_q_lt_n(const size_t p, const size_t q, const size_t n) {
    return ( q + n * p ) - (p * (p + 1)) / 2;
  }

  size_t smallest_to_end_with_sum_cap_detail(std::vector<std::pair<double,size_t> > & v, size_t ab, size_t ae, double ssr);

  /**
   * @brief Determines a vector rearrangement that will position as many of the "smallest" elements as possible at the end.
   * 
   * On exit, w will be at least as long as v and will contain a rearrangement of the indices of v
   * such that as many "small" elements as possible are at the end of the vector while keeping the sum of these
   * "small" elements below the given tolerance t.
   * The magnitude of each element is determined via m, i.e. m(v[i]) is the magnitude of v[i].
   * Note that all of the elements may be rearranged, and they are not guaranteed to be in any particular order
   * except that the the last so many will be the smallest.
   * The function returns the number of "small" elements that are rearranged to the end.
   * 
   * The time complexity of this function is O(N) where N is the length of v.
   * 
   * If one wished to reorder the elements of v to adopt the same order as w, one could use the following code:
   * 
   *   std::vector<T> v2(v.size());
   *   for (size_t i = 0; i < v.size(); ++i) {
   *      v2[i] = v[w[i].second];
   *   }
   * 
   * @tparam T The type of elements in the vector.
   * @tparam U the object type that has an operator() that takes a T and returns a double (the absolute value).
   * @param v The vector to determine the rearrangement for.
   * @param w On exit, w contains the rearrangement of the indices of v (along with the corresponding element magnitudes).
   * @param t The tolerance for the sum of the "small" elements.
   * @param m The object to use to determine element magnitudes.
   * 
   * @return The number of "small" elements that the rearrangement put at the end.
   */
  template <typename T, typename U>
  size_t smallest_to_end_with_sum_cap(const std::vector<T> & v, std::vector<std::pair<double,size_t> > & w, const double t, U m) {

      // ensure that w is at least as long as v
      if ( w.size() < v.size() ) {
          w.resize(v.size());
      }

      // Populate the vector of absolute values and original indices.
      // Note that for now we flip the sign so that "ascending order"
      // will put larger magnitudes first.
      for (size_t i = 0; i < v.size(); ++i) {
          w[i].first = -m(v[i]);
          w[i].second = i;
      }

      // determine the rearrangement
      const size_t nsmall = smallest_to_end_with_sum_cap_detail(w, 0, v.size(), t);

      // unflip the signs
      for (size_t i = 0; i < v.size(); ++i) {
          w[i].first = -w[i].first;
      }

      // return the number of "small" elements that the rearrangement put at the end
      return nsmall;

  }

  // These are wrappers around the corresponding OpenMP functionality that allow us
  // to avoid needing to include omp.h everywhere, which is particularly helpful in
  // getting the cython interface to compile correctly.
  void thread_barrier();
  int get_thread_num();
  int get_num_threads();

  /**
   * @brief Perform a parallel reduction of vector elements.
   * 
   *   On exit, the first element has been overwritten with the reduction result
   *   and other elements may be modified.
   * 
   * @tparam T The type of elements to reduce
   * @tparam U A type that has an operator() that takes two T's and overwrites the first with the combination of the two.
   * @param v The vector of elements to reduce.
   * @param op The object that will combine two elements.
   */
  template <typename T, typename U>
  void thread_reduce(std::vector<T> & v, U & op) {

    // Get the thread ID and number of threads.
    const int tid = sgchol::get_thread_num();
    const int nthread = sgchol::get_num_threads();

    //// Check that we're in a parallel region.
    //if (tid == 0 && ! omp_in_parallel()) {
    //  std::cerr << "thread_reduce: Must be called within a parallel region." << std::endl;
    //  throw std::runtime_error("thread_reduce: Must be called within a parallel region.");
    //}

    // Make sure all threads are ready to start.
    sgchol::thread_barrier();

    // Initialize how many items are left.
    int nl = v.size();

    // Combine items in pairs until they're all combined into one.
    while (nl > 1) {

      // Get the number of combinations to do in this round.
      const int nc = std::min(nl / 2, nthread);

      // Combine the last so many elements with the first so many elements.
      if (tid < nc)
        op(v.at(tid), v.at(nl - 1 - tid));

      // update the number of items left to combine
      nl -= nc;

      // Make sure all of this round's combinations are finished.
      sgchol::thread_barrier();

    }

    // the overall result is now in the first element

  }

}

#endif