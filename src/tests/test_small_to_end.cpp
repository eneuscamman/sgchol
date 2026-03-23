#include <string>
#include <iostream>
#include <algorithm>
#include <numeric>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <random>
#include "../utilities.hpp"
#include "../timers.hpp"

void test_small_to_end() {

    const size_t seed = 57927;
    std::mt19937 gen(seed);
    std::normal_distribution<double> dist(0.0, 0.2);

    std::vector<double> v;
    const size_t res_len = 20000;
    v.reserve(res_len);
    std::vector<std::pair<double,size_t> > w(res_len);
    for (size_t len = 10000; len <= res_len; len += 2000) {

        v.resize(len);
        for (size_t i = 0; i < len; i++) {
            v[i] = dist(gen);
        }

        // set tolerance
        const double t = 0.1 * (len/100);

        // figure out the reordering that puts the most small elements at the end while keeping their sum below t
        sgchol::PrintOnDestructTimer timer("time for len = " + std::to_string(len));
        timer.toggle();
        const size_t nsmall = sgchol::smallest_to_end_with_sum_cap(v, w, t, [](double x) { return std::abs(x); });
        timer.toggle();

        std::sort(w.begin() + len - nsmall,
                  w.begin() + len,
                  [](const std::pair<double,size_t>& a, const std::pair<double,size_t>& b) {
                      auto aa = std::make_pair(-a.first, a.second);
                      auto bb = std::make_pair(-b.first, b.second);
                      return aa < bb;
                  }
        );

        // ensure that the reordering is correct
        for (size_t i = 0; i < len; i++) {
            v[i] = std::abs(v[i]);
        }
        std::sort(v.begin(), v.end(), std::greater<double>());
        double s = 0.0;
        for (size_t i = 0; i < nsmall; i++) {
            assert( v.at(len-1-i) == w.at(len-1-i).first );
            s += w.at(len-1-i).first;
        }

        // ensure that the sum of "small" elements is below t
        assert( s <= t );

        // ensure that adding one more element would exceed t
        assert( s + v.at(len-1-nsmall) > t );

    }

    std::cout << "Tests of smallest_to_end_with_sum_cap passed!" << std::endl;

}

int main() {

    test_small_to_end();

    return 0;
}
