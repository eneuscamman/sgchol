/**
 * @file int_engine_base.cpp
 * @brief Implementation related to the IntEngineBase class.
 */

#include <cstdlib>
#include <vector>
#include <iostream>
#include <exception>
#include <stdexcept>
#include <omp.h>
#include "int_engine_base.hpp"

/**
 * @brief Get the total number of atomic orbitals (nao).
 * 
 * @return The total number of atomic orbitals.
 */
size_t sgchol::IntEngineBase::nao() {
    size_t n = 0;
    const size_t s_end = nshell();
    for (size_t s = 0; s < s_end; s++) {
        n += aos_in_shell(s);
    }
    return n;
}

/**
 * @brief Calculates the starting and stopping indices for each shell.
 * 
 * Each shell of integrals ranges over a contiguous set of atomic orbitals.
 * This function prepares vectors that hold the corresponding starting and stopping indices.
 * To loop over the AO indices for shell s, one would use the following code:
 * 
 *   for (size_t p = starts.at(s); p < stops.at(s); p++) {
 *      // do something with p
 *   }
 * 
 * @param starts On exit, this vector contains the starting indices for each shell.
 * @param stops  On exit, this vector contains the stopping indices for each shell.
 */
void sgchol::IntEngineBase::get_shell_starts_and_stops(std::vector<size_t> & starts, std::vector<size_t> & stops) {
    starts.resize(nshell());
    stops.resize(nshell());
    starts.at(0) = 0;
    const size_t s_end = nshell();
    for (size_t s = 0; s < s_end; s++) {
        stops.at(s) = starts.at(s) + aos_in_shell(s);
        if (s + 1 < s_end) {
            starts.at(s + 1) = stops.at(s);
        }
    }
}

/**
 * @brief Creates mapping of atomic orbitals (AOs) to their corresponding shells.
 * 
 * The shell index represents the shell to which the AO belongs.
 * To use this mapping to get the shell index for AO index `i`, one would use the following code:
 * 
 *   const auto map_ao2s = ie->get_ao_to_shell_map(); // ie is a pointer to an IntEngineBase object
 *   size_t s = map_ao2s.at(i); // i is an AO index
 * 
 * @return A vector holding the mapping of AOs to shells whose length is the number of AOs.
 * 
 * @throws std::runtime_error if the shell size is unreasonable or if not all shells get filled.
 */
std::vector<size_t> sgchol::IntEngineBase::get_ao_to_shell_map() {
    const size_t n = nao();
    std::vector<size_t> map_ao_to_shell(n);
    size_t i = 0; // current AO index
    size_t j = 0; // AO index at start of current shell
    size_t s = 0; // current shell index
    size_t a = aos_in_shell(s); // size of current shell
    while ( i < n ) {
        if ( a < 1 || a > n ) {
            std::cerr << "Shell " << s << " had and unreasonable shell size of " << a << std::endl;
            throw std::runtime_error("Bad shell size");
        }
        map_ao_to_shell.at(i) = s;
        i++;
        if ( i == n ) {
            if ( s + 1 != nshell() ) {
                std::cerr << "Shell index only got to " << s << " in get_map_ao_to_shell when nshell = " << nshell() << std::endl;
                throw std::runtime_error("Did not fill all shells");
            }
        } else if ( i == j + a ) {
            j = i;
            s++;
            a = aos_in_shell(s);
        }
    }
    return map_ao_to_shell;
}

/**
 * @brief Fills an array with the dense 4-index ERIs (Electron Repulsion Integrals).
 * 
 * The array is assumed to be pre-allocated with the correct size.
 * 
 * @param ie Pointer to a child of IntEngineBase that will calculate the ERIs.
 * @param eris Pointer to an array of length at least m*m*m*m, where m is the number of atomic orbitals.
 */
void sgchol::fill_dense_4index_eris(IntEngineBase * ie, double * eris) {

    // get numbers of AOs and shells
    const size_t nao = ie->nao();
    const size_t nshell = ie->nshell();

    // get shell starts and stops
    std::vector<size_t> sh_sta, sh_sto;
    ie->get_shell_starts_and_stops(sh_sta, sh_sto);

    // fill the array
    #pragma omp parallel for
    for (size_t s4 = 0; s4 < nshell; s4++) {
        std::vector<double> int_block;
        for (size_t s3 = 0; s3 < nshell; s3++) {
            for (size_t s2 = 0; s2 < nshell; s2++) {
                for (size_t s1 = 0; s1 < nshell; s1++) {
                    ie->fill_block(s1, s2, s3, s4, int_block);
                    const size_t st1 = sh_sta.at(s1);
                    const size_t st2 = sh_sta.at(s2);
                    const size_t st3 = sh_sta.at(s3);
                    const size_t st4 = sh_sta.at(s4);
                    const size_t n1 = sh_sto.at(s1) - sh_sta.at(s1);
                    const size_t n2 = sh_sto.at(s2) - sh_sta.at(s2);
                    const size_t n3 = sh_sto.at(s3) - sh_sta.at(s3);
                    const size_t n4 = sh_sto.at(s4) - sh_sta.at(s4);
                    size_t a = 0;
                    for (size_t i4 = 0; i4 < n4; i4++)
                    for (size_t i3 = 0; i3 < n3; i3++)
                    for (size_t i2 = 0; i2 < n2; i2++)
                    for (size_t i1 = 0; i1 < n1; i1++) {
                        const size_t idx1 = st1 + i1;
                        const size_t idx2 = st2 + i2;
                        const size_t idx3 = st3 + i3;
                        const size_t idx4 = st4 + i4;
                        const size_t idx = idx1 + idx2*nao + idx3*nao*nao + idx4*nao*nao*nao;
                        eris[idx] = int_block.at(a++);
                    }
                    if ( a != n1*n2*n3*n4 ) {
                        #pragma omp critical
                        {
                            std::cerr << "Error in fill_dense_4index_eris: a != n1*n2*n3*n4" << std::endl;
                            throw std::runtime_error("Error in fill_dense_4index_eris: a != n1*n2*n3*n4");
                        }
                    }
                }
            }
        }
    }

}

/**
 * @brief Fills a vector with the dense 4-index ERIs (Electron Repulsion Integrals).
 * 
 * The vector is resized to m*m*m*m, where m is the number of atomic orbitals.
 * 
 * @param ie Pointer to a child of IntEngineBase that will calculate the ERIs.
 * @param eris On exit, this vector contains the ERIs.
 */
void sgchol::fill_dense_4index_eris(IntEngineBase * ie, std::vector<double> & eris) {

    // size the vector correctly
    const size_t nao = ie->nao();
    eris.resize(nao*nao*nao*nao, 0.0);

    // fill the vector
    fill_dense_4index_eris(ie, eris.data());

}

void sgchol::IntEngineBase::initialize_for_all_threads() {
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        initialize_for_thread(tid);
    }
}

void sgchol::IntEngineBase::finalize_for_all_threads() {
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        finalize_for_thread(tid);
    }
}
