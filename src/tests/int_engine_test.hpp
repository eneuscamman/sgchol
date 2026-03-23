#ifndef SGCHOLESKY_TESTS_INT_ENGINE_TEST_HPP
#define SGCHOLESKY_TESTS_INT_ENGINE_TEST_HPP

#include <string>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <cassert>
#include <exception>
#include <stdexcept>
#include "../int_engine_base.hpp"

namespace sgchol {

namespace tests {

class IntEngineTest : public sgchol::IntEngineBase {

public:

    /**
     * @brief Get the number of shells.
     *
     * @return The number of shells.
     */
    size_t nshell() override { return m_nshell; }

    /**
     * @brief Tells how many atomic orbitals are in the given shell.
     *
     * @param s The index of the shell.
     * @return The number of AOs in the shell.
     */
    size_t aos_in_shell(const size_t s) override { return m_shell_sizes.at(s); }

    /**
     * @brief Fills a block of integrals into the given vector.
     *
     * This function fills a block of integrals for the shell quartet (p,q,r,s) into the provided vector.
     * The indexation is "column-major", i.e. the index for p is the fastest index while the one for s is the slowest index.
     * Note that the provided integrals vector is resized only if necessary.
     * If it is already large enough, any extra elements at the end are left untouched.
     *
     * @param p The index of the 1st shell
     * @param q The index of the 2nd shell
     * @param r The index of the 3rd shell
     * @param s The index of the 4th shell
     * @param integrals The vector to store the block of integrals in.
     */
    void fill_block(const size_t p, const size_t q, const size_t r, const size_t s, std::vector<double> & integrals) override {

        // resizes the block if necessary and fill it with zeros
        const size_t block_size = aos_in_shell(p) * aos_in_shell(q) * aos_in_shell(r) * aos_in_shell(s);
        if (integrals.size() < block_size) {
            integrals.resize(block_size);
        }
        std::fill(integrals.begin(), integrals.begin() + block_size, 0.0);

        // fill the block with the integrals
        const size_t n = this->nao();
        const size_t pstride = 1;
        const size_t qstride = pstride * m_shell_sizes.at(p);
        const size_t rstride = qstride * m_shell_sizes.at(q);
        const size_t sstride = rstride * m_shell_sizes.at(r);
        const size_t pstart = m_shell_strts.at(p);
        const size_t qstart = m_shell_strts.at(q);
        const size_t rstart = m_shell_strts.at(r);
        const size_t sstart = m_shell_strts.at(s);
        for (size_t pp = pstart; pp < m_shell_stops.at(p); pp++) {
            for (size_t qq = qstart; qq < m_shell_stops.at(q); qq++) {
                for (size_t rr = rstart; rr < m_shell_stops.at(r); rr++) {
                    for (size_t ss = sstart; ss < m_shell_stops.at(s); ss++) {
                        integrals.at(   (pp-pstart) * pstride
                                      + (qq-qstart) * qstride
                                      + (rr-rstart) * rstride
                                      + (ss-sstart) * sstride ) = m_dense_teis.at(ss*n*n*n + rr*n*n + qq*n + pp);
                    }
                }
            }
        }

    }

    /**
     * @brief Performs any initialization that is needed for a given thread.
     * 
     * @param tid The thread ID.
     */
    void initialize_for_thread(const int tid) override {}

    /**
     * @brief Performs any finalization that is needed for a given thread.
     * 
     * @param tid The thread ID.
     */
    void finalize_for_thread(const int tid) override {}

    /**
     * @brief Constructs an IntEngineTest object by reading in the two electron integrals from a file.
     * 
     * @param fname The file name to be used.
     */
    IntEngineTest(const std::string & fname) {

        std::ifstream file(fname);
        if (file.is_open()) {

            // read in number of shells
            std::string word;
            file >> word >> m_nshell;
            if (file.eof()) {
                std::cerr << "In file: " << fname << std::endl;
                std::cerr << "Unexpected end of file when reading number of shells" << std::endl;
                throw std::runtime_error("Unexpected end of file");
            } else if (file.fail()) {
                std::cerr << "In file: " << fname << std::endl;
                std::cerr << "Failed to read number of shells" << std::endl;
                throw std::runtime_error("Failed to read number of shells");
            }
            
            // read in number of AOs in each shell
            m_shell_sizes.resize(m_nshell); 
            file >> word >> word;
            for (size_t i = 0; i < m_nshell; i++) {
                file >> m_shell_sizes.at(i);
                if (file.eof()) {
                    std::cerr << "In file: " << fname << std::endl;
                    std::cerr << "Unexpected end of file when reading shell sizes" << std::endl;
                    throw std::runtime_error("Unexpected end of file");
                } else if (file.fail()) {
                    std::cerr << "In file: " << fname << std::endl;
                    std::cerr << "Failed to read shell sizes" << std::endl;
                    throw std::runtime_error("Failed to read shell sizes");
                }
            }

            // read in two electron integrals
            const size_t n = nao();
            m_dense_teis.assign(n*n*n*n, 0.0);
            size_t p, q, r, s;
            double value;
            auto check_pqrs_range = [n](size_t x) {
                if (x >= n) {
                    std::cerr << "Two electron integral index out of range: " << x << std::endl;
                    throw std::runtime_error("Two electron integral index out of range");
                }
            };
            file >> word >> word;
            while ( ! (file >> p >> q >> r >> s >> value).eof() ) {
                if (file.fail()) {
                    std::cerr << "In file: " << fname << std::endl;
                    std::cerr << "Bad two electron integral line" << std::endl;
                    throw std::runtime_error("Bad two electron integral line");
                }
                check_pqrs_range(p);
                check_pqrs_range(q);
                check_pqrs_range(r);
                check_pqrs_range(s);
                m_dense_teis.at(s*n*n*n + r*n*n + q*n + p) = value;
                m_dense_teis.at(r*n*n*n + s*n*n + q*n + p) = value;
                m_dense_teis.at(s*n*n*n + r*n*n + p*n + q) = value;
                m_dense_teis.at(r*n*n*n + s*n*n + p*n + q) = value;
                m_dense_teis.at(p*n*n*n + q*n*n + r*n + s) = value;
                m_dense_teis.at(p*n*n*n + q*n*n + s*n + r) = value;
                m_dense_teis.at(q*n*n*n + p*n*n + r*n + s) = value;
                m_dense_teis.at(q*n*n*n + p*n*n + s*n + r) = value;
            }

        } else {
            std::cerr << "Failed to open file: " << fname << std::endl;
            throw std::runtime_error("Failed to open file");
        }

        get_shell_starts_and_stops(m_shell_strts, m_shell_stops);
        if (m_shell_stops.back() != nao()) {
            std::cerr << "Last shell stop is not equal to number of AOs;  Instead, it is " << m_shell_stops.back() << std::endl;
            throw std::runtime_error("Last shell stop is not equal to number of AOs");
        }

    }

    static void compare_teis(const IntEngineTest & e1, const IntEngineTest & e2) {
        double max_diff = 0.0;
        for (size_t i = 0; i < e1.m_dense_teis.size(); i++) {
            const double diff = std::abs(e1.m_dense_teis.at(i) - e2.m_dense_teis.at(i));
            if (diff > max_diff) {
                max_diff = diff;
            }
        }
        std::cout << "Largest difference: " << std::scientific << std::setprecision(4) << max_diff << std::endl;
        if (max_diff > 2.0e-15) {
            std::cerr << "Largest difference is too large: " << max_diff << std::endl;
            throw std::runtime_error("Largest difference is too large");
        }
    }

    void verify_two_electron_integrals(const std::vector<double> & dense_integrals, const double tol) {
        assert(dense_integrals.size() == m_dense_teis.size());
        double max_diff = -1.0;
        size_t mdi = 0;
        for (size_t i = 0; i < dense_integrals.size(); i++) {
            const double diff = std::abs(dense_integrals.at(i) - m_dense_teis.at(i));
            if ( diff > max_diff ) {
                max_diff = diff;
                mdi = i;
            }
        }
        if (max_diff > tol) {
            const size_t m = this->nao();
            const size_t p = mdi % m;
            const size_t q = (mdi / m) % m;
            const size_t r = (mdi / (m*m)) % m;
            const size_t s = (mdi / (m*m*m)) % m;
            std::cerr << "Error in verify_two_electron_integrals." << std::endl << std::endl
                        << "dense_integrals[" << mdi << "] = "
                        << std::setw(24) << std::scientific << std::setprecision(15) << dense_integrals.at(mdi) << std::endl
                        << "   m_dense_teis[" << mdi << "] = "
                        << std::setw(24) << std::scientific << std::setprecision(15) << m_dense_teis.at(mdi) << std::endl
                        << std::endl
                        << "          p = " << p << std::endl
                        << "          q = " << q << std::endl
                        << "          r = " << r << std::endl
                        << "          s = " << s << std::endl
                        << std::endl << " difference = "
                        << std::scientific << std::setprecision(4) << max_diff << std::endl
                        << "        tol = "
                        << std::scientific << std::setprecision(4) << tol << std::endl << std::endl;
            throw std::runtime_error("Error in verify_two_electron_integrals");
        }
        std::cout << std::endl << "Accuracy of ERIs verified.  Max difference was "
                  << std::scientific << std::setprecision(4) << max_diff << std::endl << std::endl;
    }

private:

    size_t m_nshell;
    std::vector<size_t> m_shell_sizes;
    std::vector<size_t> m_shell_strts;
    std::vector<size_t> m_shell_stops;
    std::vector<double> m_dense_teis;

};

} // end namespace tests

} // end namespace sgchol

#endif