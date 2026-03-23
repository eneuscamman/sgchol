#include <iostream>
#include <iomanip>
#include <cassert>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <random>
#include "../median_of_medians.hpp"

// quick template class for uniform distribution
template<typename T> class MyUniformDist {
    public:
        MyUniformDist(T min, T max) : m_dist(min, max) {}

        T operator()(std::mt19937_64 & gen) {
            return m_dist(gen);
        }

    private:
        std::uniform_int_distribution<T> m_dist;
};

// now specialize the class for doubles
template<> class MyUniformDist<double> {
    public:
        MyUniformDist(double min, double max) : m_dist(min, max) {}

        double operator()(std::mt19937_64 & gen) {
            return m_dist(gen);
        }

    private:
        std::uniform_real_distribution<double> m_dist;
};

// function to generate random vectors
template<typename T>
std::vector<T> make_rand_vec(const size_t n, unsigned seed, const T min, const T max) {
    std::vector<T> vec(n);
    std::mt19937_64 gen(seed);
    MyUniformDist<T> dis(min, max);
    for (size_t i = 0; i < n; ++i) {
        vec.at(i) = dis(gen);
    }
    return vec;
}

void test_kth_smallest_to_front() {

    // Test case 1
    {
        std::cout << "starting test_kth_smallest_to_front case 1" << std::endl;
        auto vec = make_rand_vec<int>(1017, 7593, -20, 100);
        std::vector<int> vcopy(vec);
        sgchol::mm5::kth_smallest_to_front(vec.size(), 412, vec.data());
        std::sort(vcopy.begin(), vcopy.end());
        assert(vec.at(0) == vcopy.at(412));
        std::cout << "finished test_kth_smallest_to_front case 1" << std::endl;
    }

    // Test case 2
    {
        std::cout << "starting test_kth_smallest_to_front case 2" << std::endl;
        auto vec = make_rand_vec<double>(3550, 1592, 17.7, 103225.2);
        std::vector<double> vcopy(vec);
        sgchol::mm5::kth_smallest_to_front(vec.size(), 3100, vec.data());
        std::sort(vcopy.begin(), vcopy.end());
        assert(vec.at(0) == vcopy.at(3100));
        std::cout << "finished test_kth_smallest_to_front case 2" << std::endl;
    }

    // Test case 3
    {
        std::cout << "starting test_kth_smallest_to_front case 3" << std::endl;
        std::vector<std::pair<double,size_t>> vec;
        {
            auto vecd = make_rand_vec<double>(500, 4432, -10.0, 10.0);
            for (size_t i = 0; i < vecd.size(); ++i)
                vec.push_back(std::make_pair(vecd.at(i), i));
        }
        std::vector<std::pair<double,size_t>> vcopy(vec);
        sgchol::mm5::kth_smallest_to_front(vec.size(), 0, vec.data());
        std::sort(vcopy.begin(), vcopy.end());
        assert(vec.at(0) == vcopy.at(0));
        sgchol::mm5::kth_smallest_to_front(vec.size(), 117, vec.data());
        assert(vec.at(0) == vcopy.at(117));
        sgchol::mm5::kth_smallest_to_front(vec.size(), 499, vec.data());
        assert(vec.at(0) == vcopy.at(499));
        std::cout << "finished test_kth_smallest_to_front case 3" << std::endl;
    }

    // Test case 4
    {
        std::cout << "starting test_kth_smallest_to_front case 4" << std::endl;
        auto vec = make_rand_vec<size_t>(21, 1122, 0, 1000);
        std::vector<size_t> vcopy(vec);
        sgchol::mm5::kth_smallest_to_front(vec.size(), 10, vec.data());
        std::sort(vcopy.begin(), vcopy.end());
        assert(vec.at(0) == vcopy.at(10));
        std::cout << "finished test_kth_smallest_to_front case 4" << std::endl;
    }

}

int main() {

    test_kth_smallest_to_front();

    std::cout << "\nAll tests of mm5 functions passed!\n" << std::endl;

    return 0;

}