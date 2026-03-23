/**
 * @file tiled_ao2mo_loc_and_o1.cpp
 * @brief Implements the AO-to-MO two-electron integral transformations with localized MOs and O(1)-range MOs.
 */

#include <iostream>
#include <exception>
#include <stdexcept>
#include <numeric>
#include <algorithm>
#include <cctype>
#include <omp.h>
#include "tiled_cf.hpp"
#include "timers.hpp"
#include "tiled_ao2mo_loc_and_o1.hpp"

namespace sgchol {

namespace detail_ao2mo_loc_and_o1 {

/**
 * @class IntegralBlock
 * @brief holds info and a data array for a block of integrals
 */
class IntegralBlock {

    public:

        /**
         * @brief the character for the localized MOs
         */
        static char lc;

        /**
         * @brief The post-transposition 4-character code for the MO indices of the block.
         */
        std::string code;

        /**
         * @brief The storage for the block of integrals.
         */
        double * const data;

        /**
         * @brief The transposition of the requested MO indices performed during the AO-to-MO transformation.
         */
        size_t transposition[4];

        /**
         * @brief The index ranges for the four indices (in the order before the transposition).
         */
        size_t ind_ranges[4];

        /**
         * @brief Get the number of elements in the block.
         */
        size_t nelem() const { return ind_ranges[0] * ind_ranges[1] * ind_ranges[2] * ind_ranges[3]; }

        template <typename T>
        IntegralBlock(const std::string & code_in, double * d, T & nmo_getter);

        void set_transposition_with_local(const std::string & code_in);
        void set_transposition_without_local(const std::string & code_in);
        void undo_transposition(std::vector<double> & work_vec);

};

char IntegralBlock::lc = '0';

/**
 * @brief Constructor for the IntegralBlock, which sets up for transposition to and from friendly index orderings.
 *
 * @tparam T A type that has an operator() that returns the number of MOs for a given character code.
 * @param code_in The 4-character code telling which MO indices are in the block.
 * @param d Pointer to the storage for the block of integrals.
 * @param nmo_getter An opject whose operator() returns the number of MOs for a given character code.
 */
template <typename T>
IntegralBlock::IntegralBlock(const std::string & code_in, double * d, T & nmo_getter)
 : code(code_in), transposition{0,1,2,3}, data(d) {

    // record the index ranges
    for (size_t i = 0; i < 4; i++) {
        ind_ranges[i] = nmo_getter(code_in.at(i));
    }

    // zero out the data vector
    std::fill(data, data + nelem(), 0.0);

    // set the transposition
    if (code.find(lc) != std::string::npos) {
        set_transposition_with_local(code_in);
    } else {
        set_transposition_without_local(code_in);
    }

}

void IntegralBlock::set_transposition_with_local(const std::string & code_in) {

    // make sure lc has been set
    if (lc == '0') {
        const int el = __LINE__ - 1;
        std::cerr << "error on line " << el << " of " << __FILE__ << ": "
                  << "set_transposition_with_local called before setting the local index code character" << std::endl;
        throw std::runtime_error("set_transposition_with_local called before setting the local index code character");
    }

    // modify transposition to get the local index in the last position
    if ( code.at(2) != lc && code.at(3) != lc ) {
        std::swap(code[0], code[2]);
        std::swap(code[1], code[3]);
        std::swap(transposition[0], transposition[2]);
        std::swap(transposition[1], transposition[3]);
    }
    if ( code.at(3) != lc) {
        std::swap(code[2], code[3]);
        std::swap(transposition[2], transposition[3]);
    }
    if ( code.at(3) != lc) {
        const int el = __LINE__ - 1;
        std::cerr << "error on line " << el << " of " << __FILE__ << " for code " << code_in << ":\n"
                  << "  set_transposition_with_local could not get the local index in the last position" << std::endl;
        throw std::runtime_error("set_transposition_with_local could not get the local index in the last position");
    }

    // if the first index is O(1) and the second is not, swap them
    if ( std::islower(code.at(0)) && ! std::islower(code.at(1)) ) {
        std::swap(code[0], code[1]);
        std::swap(transposition[0], transposition[1]);
    }

    // if the first index is the local index and the second is not, swap them
    if ( code.at(0) == lc && code.at(1) != lc ) {
        std::swap(code[0], code[1]);
        std::swap(transposition[0], transposition[1]);
    }

    // for the case of O(N)-local-O(1)-local, swap to O(1)-local-O(N)-local
    if ( code.at(1) == lc && code.at(3) == lc && std::isupper(code.at(0)) && std::islower(code.at(2)) ) {
        std::swap(code[0], code[2]);
        std::swap(code[1], code[3]);
        std::swap(transposition[0], transposition[2]);
        std::swap(transposition[1], transposition[3]);
    }

}

void IntegralBlock::set_transposition_without_local(const std::string & code_in) {

    // if the first index is O(1) and the second is not, swap them
    if ( std::islower(code.at(0)) && ! std::islower(code.at(1)) ) {
        std::swap(code[0], code[1]);
        std::swap(transposition[0], transposition[1]);
    }

    // if the third index is O(1) but the forth is not, swap them
    if ( std::islower(code.at(2)) && ! std::islower(code.at(3)) ) {
        std::swap(code[2], code[3]);
        std::swap(transposition[2], transposition[3]);
    }

    // if the first two indices are O(1) but the 3rd and 4th are not, swap them
    if ( ( std::islower(code.at(0)) && std::islower(code.at(1)) ) && ! ( std::islower(code.at(2)) && std::islower(code.at(3)) ) ) {
        std::swap(code[0], code[2]);
        std::swap(code[1], code[3]);
        std::swap(transposition[0], transposition[2]);
        std::swap(transposition[1], transposition[3]);
    }

}

void IntegralBlock::undo_transposition(std::vector<double> & work_vec) {
    
        // make sure the work vector is big enough
        if (work_vec.size() < nelem()) {
            const int el = __LINE__ - 1;
            std::cerr << "error in IntegralBlock::undo_transposition on line " << el << ": work vector is too small" << std::endl;
            throw std::runtime_error("error in IntegralBlock::undo_transposition: work vector is too small");
        }

        // undo the transposition
        #pragma omp parallel
        {
            size_t inds[4];
            #pragma omp for
            for (size_t ind_p = 0; ind_p < ind_ranges[3]; ind_p++) {
                inds[3] = ind_p;
                for (inds[2] = 0; inds[2] < ind_ranges[2]; inds[2]++) {
                    for (inds[1] = 0; inds[1] < ind_ranges[1]; inds[1]++) {
                        for (inds[0] = 0; inds[0] < ind_ranges[0]; inds[0]++) {
                            work_vec.at(                                    inds[              0 ]
                                         + ind_ranges[              0 ] * ( inds[              1 ]
                                         + ind_ranges[              1 ] * ( inds[              2 ]
                                         + ind_ranges[              2 ] *   inds[              3 ] ) ) )
                               = 
                                 data[                                      inds[transposition[0]]
                                         + ind_ranges[transposition[0]] * ( inds[transposition[1]]
                                         + ind_ranges[transposition[1]] * ( inds[transposition[2]]
                                         + ind_ranges[transposition[2]] *   inds[transposition[3]] ) ) ];
                        }
                    }
                }
            }
        }

        // copy the result back to the data vector
        std::copy(work_vec.begin(), work_vec.begin() + nelem(), data);

}

} // end namespace detail_ao2mo_loc_and_o1

/**
 * @brief Performs AO-to-MO two-electron integral transformations involving a localized MO set and at least one O(1) MO set.
 *
 *  Assuming the orbitals designated as local are indeed spatially localized and that each requestede block
 *  has either two O(1) indices or one O(1) index and one local index, this function's asymptotic scaling should be O(N^3).
 *
 * @param nao The number of atomic orbitals.
 * @param lc The character code for the set of MOs that can assumed to be spatially localized.
 * @param mocoeffs A map from character codes to pairs containing the number of MOs and a pointer to the MO coefficients.
 * @param tei_requests A vector of 4-character string codes that request which blocks of two-electron MO integrals to evaluate.
 *                     Uppercase characters indicate a set of O(N) MOs, while lowercase characters indicate a set of O(1) MOs.
 * @param output_arrays A vector of pointers to storage where the requested two-electron MO integrals will be stored.
 *                      The storage should be pre-allocated and have enough space for the requested integrals.
 */
void tiled_ao2mo_loc_and_o1(const size_t nao, const char lc,
                            const std::map<char, std::pair<size_t, const double *> > & mocoeffs,
                            const std::vector<std::string> & tei_requests,
                            const std::vector<double *> & output_arrays) {

    // set up some timers
    sgchol::PrintOnDestructTimer total_timer("total for tiled_ao2mo_loc_and_o1");
    total_timer.toggle();
    sgchol::PrintOnDestructTimer undo_trans_timer("undo transpositions");
    sgchol::PrintOnDestructTimer LJbj_LJxk_Cxc_timer("LJbj_LJxk_Cxc transforms");
    sgchol::PrintOnDestructTimer LJbj_LJck_timer("LJbj_LJck transforms");
    sgchol::PrintOnDestructTimer LJai_timer("prepare LJai tensors");
    sgchol::PrintOnDestructTimer LJwi_timer("prepare LJwi tensors");
    sgchol::PrintOnDestructTimer LJxj_timer("prepare LJxj tensor");
    sgchol::PrintOnDestructTimer output_block_timer("construct output blocks");

    //std::cout << "\nEntering tiled_ao2mo_loc_and_o1" << std::endl;
    //std::cout << "\nOutput pointer addresses:" << std::endl;
    //for (size_t i = 0; i < output_arrays.size(); i++) {
    //    std::cout << output_arrays.at(i) << std::endl;
    //}
    //std::cout << std::endl;

    // typedef for convenience
    typedef detail_ao2mo_loc_and_o1::IntegralBlock IntegralBlock;

    // set the character for the localized MOs
    IntegralBlock::lc = lc;

    // Make sure that each code:
    //    1. is 4 characters long.
    //    2. contains either the localized MO character or at least two O(1) MO characters.
    //    3. contains at most three characters indicating O(N) MOs.
    for ( const std::string & tei_request : tei_requests ) {
        if ( tei_request.size() != 4 ) {
            std::cerr << "error in tiled_ao2mo_loc_and_o1: each requested code must be a 4-character string" << std::endl;
            throw std::runtime_error("error in tiled_ao2mo_loc_and_o1: each requested code must be a 4-character string");
        }
        const size_t nlower = std::count_if(tei_request.begin(), tei_request.end(), [](char b) { return std::islower(b); });
        if ( tei_request.find(lc) == std::string::npos && nlower < 2 ) {
            std::cerr << "error in tiled_ao2mo_loc_and_o1: each request must have the local index or at least two O(1) indices" << std::endl;
            throw std::runtime_error("error in tiled_ao2mo_loc_and_o1: each request must have the local index or at least two O(1) indices");
        }
        if ( std::accumulate(tei_request.begin(), tei_request.end(), 0, [](size_t a, char b) { return a + (std::isupper(b) ? 1 : 0); }) > 3 ) {
            std::cerr << "error in tiled_ao2mo_loc_and_o1: each requested code should indicate at most three O(N) indices" << std::endl;
            throw std::runtime_error("error in tiled_ao2mo_loc_and_o1: each requested code should indicate at most three O(N) indices");
        }
    }

    // get lambda function to return the number of MOs related to a character code
    auto mos_for_character = [&](const char c) -> size_t {
        auto it = mocoeffs.find(c);
        if ( it == mocoeffs.end() ) {
            std::cerr << "error in tiled_ao2mo_loc_and_o1: could not find MO coefficients for character " << c << std::endl;
            throw std::runtime_error("error in tiled_ao2mo_loc_and_o1: could not find MO coefficients for supplied character");
        }
        return it->second.first;
    };

    // Put wrappers around the output arrays and determine the transpositions from the original to our internal ordering.
    output_block_timer.toggle();
    std::vector<IntegralBlock> output_blocks;
    for (size_t i = 0; i < tei_requests.size(); i++) {
        const std::string & tei_request = tei_requests.at(i);
        double * const output_array = output_arrays.at(i);
        output_blocks.push_back(IntegralBlock(tei_request, output_array, mos_for_character));
    }
    output_block_timer.toggle();

    // get the stored LJxy tiled Cholesky factorization
    const TiledCholFacJJxxyy & LJxy = get_stored_LJxy(nao);

    // get the largest number of MOs in any of the input MO coefficient sets
    const size_t max_nmo = std::max_element(mocoeffs.begin(), mocoeffs.end(),
                                            [](const std::pair<char, std::pair<size_t, const double * const> > & a,
                                               const std::pair<char, std::pair<size_t, const double * const> > & b)
                                               { return a.second.first < b.second.first; }
                                           )->second.first;

    // get lambda function to set up MO coefficients in a vector from the supplied map
    std::vector<double> mocoeff_work_vec;
    mocoeff_work_vec.reserve(nao * max_nmo);
    auto setup_mocoeff_vector = [&](const char c) -> std::vector<double> * {
        auto it = mocoeffs.find(c);
        if ( it == mocoeffs.end() ) {
            std::cerr << "error in tiled_ao2mo_loc_and_o1: could not find MO coefficients for character " << c << std::endl;
            throw std::runtime_error("error in tiled_ao2mo_loc_and_o1: could not find MO coefficients for supplied character");
        }
        const double * const mocoeff_ptr = it->second.second;
        const size_t nmo = it->second.first;
        mocoeff_work_vec.assign(mocoeff_ptr, mocoeff_ptr + nmo * nao);
        return &mocoeff_work_vec;
    };

    // if we need it, evaluate the LJxj tensor, where j is the local index
    LJxj_timer.toggle();
    std::unique_ptr<TiledCholFacJJxxjj> LJxj_ptr;
    if ( std::count_if(tei_requests.begin(), tei_requests.end(), [=](const std::string & s) { return s.find(lc) != std::string::npos; }) > 0 ) {
        //std::cout << "STATUS CHECK: about to evaluate the LJxj tensor" << std::endl;
        LJxj_ptr.reset(new TiledCholFacJJxxjj(LJxy, *setup_mocoeff_vector(lc)));
        //std::cout << "STATUS CHECK: evaluated the LJxj tensor" << std::endl << std::endl;
    }
    LJxj_timer.toggle();

    // lambda function to tell if a code is of the form O(N)-O(1)-O(N)-local
    auto code_is_N1NL = [=](const std::string & code) -> bool {
        return std::isupper(code.at(0)) && std::islower(code.at(1)) && std::isupper(code.at(2)) && code.at(3) == lc;
    };

    // lambda function to tell if a code is of the form O(N)-O(1)-O(1)-local
    auto code_is_N11L = [=](const std::string & code) -> bool {
        return std::isupper(code.at(0)) && std::islower(code.at(1)) && std::islower(code.at(2)) && code.at(3) == lc;
    };

    // lambda function to tell if a code is of the form O(1)-O(1)-O(N)-local
    auto code_is_11NL = [=](const std::string & code) -> bool {
        return std::islower(code.at(0)) && std::islower(code.at(1)) && std::isupper(code.at(2)) && code.at(3) == lc;
    };

    // lambda function to tell if a code is of the form O(1)-O(1)-O(1)-local
    auto code_is_111L = [=](const std::string & code) -> bool {
        return std::islower(code.at(0)) && std::islower(code.at(1)) && std::islower(code.at(2)) && code.at(3) == lc;
    };

    // lambda function to tell if a code is of the form O(N)-O(1)-O(N)-O(1)
    auto code_is_N1N1 = [](const std::string & code) -> bool {
        return std::isupper(code.at(0)) && std::islower(code.at(1)) && std::isupper(code.at(2)) && std::islower(code.at(3));
    };

    // lambda function to tell if a code is of the form O(N)-O(1)-O(1)-O(1)
    auto code_is_N111 = [](const std::string & code) -> bool {
        return std::isupper(code.at(0)) && std::islower(code.at(1)) && std::islower(code.at(2)) && std::islower(code.at(3));
    };

    // lambda function to tell if a code is of the form O(1)-O(1)-O(1)-O(1)
    auto code_is_1111 = [](const std::string & code) -> bool {
        return std::islower(code.at(0)) && std::islower(code.at(1)) && std::islower(code.at(2)) && std::islower(code.at(3));
    };

    // lambda function to tell if a code is of the form O(1)-local-O(N)-local
    auto code_is_1LNL = [=](const std::string & code) -> bool {
        return std::islower(code.at(0)) && code.at(1) == lc && std::isupper(code.at(2)) && code.at(3) == lc;
    };

    // lambda function to tell if a code is of the form O(1)-local-O(1)-local
    auto code_is_1L1L = [=](const std::string & code) -> bool {
        return std::islower(code.at(0)) && code.at(1) == lc && std::islower(code.at(2)) && code.at(3) == lc;
    };

    //std::cout << "STATUS CHECK: about to evaluate any LJwi tensors" << std::endl;

    // evaluate any LJwi tensors (where i is O(1)) that will be needed
    LJwi_timer.toggle();
    std::map<char, std::unique_ptr<TiledCholFacJJxxjj> > LJwi_map;
    for ( const IntegralBlock & block : output_blocks ) {
        if ( (    code_is_N1NL(block.code) || code_is_N11L(block.code) || code_is_11NL(block.code)
               || code_is_111L(block.code) || code_is_N1N1(block.code) || code_is_N111(block.code) 
               || code_is_1111(block.code) )
             && LJwi_map.find(block.code.at(1)) == LJwi_map.end() ) {
            LJwi_map[block.code.at(1)].reset(new TiledCholFacJJxxjj(LJxy, *setup_mocoeff_vector(block.code.at(1))));
        }
        if ( ( code_is_N1N1(block.code) || code_is_N111(block.code) || code_is_1111(block.code) )
             && LJwi_map.find(block.code.at(3)) == LJwi_map.end() ) {
            LJwi_map[block.code.at(3)].reset(new TiledCholFacJJxxjj(LJxy, *setup_mocoeff_vector(block.code.at(3))));
        }
    }
    LJwi_timer.toggle();

    //std::cout << "STATUS CHECK: evaluated LJwi tensors" << std::endl << std::endl;
    //std::cout << "STATUS CHECK: about to evaluate any LJai tensors" << std::endl;

    // evaluate any LJai tensors (where at most one of (a,i) is O(N)) that will be needed
    LJai_timer.toggle();
    std::map<std::pair<char,char>, std::unique_ptr<TiledCholFacJJbbjj> > LJai_map;
    for ( const IntegralBlock & block : output_blocks ) {
        
        // when first two indices do not include the local index but have at least one O(1) index
        auto key = std::make_pair(block.code.at(0), block.code.at(1));
        if ( (    code_is_11NL(block.code) || code_is_N1NL(block.code) || code_is_N11L(block.code)
               || code_is_111L(block.code) || code_is_N1N1(block.code) || code_is_N111(block.code)
               || code_is_1111(block.code) )
             && LJai_map.find(key) == LJai_map.end() ) {
            LJai_map[key].reset(new TiledCholFacJJbbjj(*LJwi_map.at(key.second), *setup_mocoeff_vector(key.first)));
        }

        // when first two indices include the local index and have at least one O(1) index
        if ( ( code_is_1LNL(block.code) || code_is_1L1L(block.code) ) && LJai_map.find(key) == LJai_map.end() ) {
            //std::cout << "STATUS CHECK: building LJai when first two indices include local index and O(1) index" << std::endl;
            LJai_map[key].reset(new TiledCholFacJJbbjj(*LJxj_ptr, *setup_mocoeff_vector(key.first)));
        }

        // when last two indices do not include the local index but have at least one O(1) index
        key = std::make_pair(block.code.at(2), block.code.at(3));
        if ( ( code_is_N1N1(block.code) || code_is_N111(block.code) || code_is_1111(block.code) )
             && LJai_map.find(key) == LJai_map.end() ) {
            LJai_map[key].reset(new TiledCholFacJJbbjj(*LJwi_map.at(key.second), *setup_mocoeff_vector(key.first)));
        }

        // when last two indices include the local index and have at least one O(1) index
        if ( ( code_is_1L1L(block.code) || code_is_N11L(block.code) || code_is_111L(block.code) )
             && LJai_map.find(key) == LJai_map.end() ) {
            LJai_map[key].reset(new TiledCholFacJJbbjj(*LJxj_ptr, *setup_mocoeff_vector(key.first)));
        }

    }
    LJai_timer.toggle();

    //std::cout << "STATUS CHECK: evaluated LJwi tensors" << std::endl << std::endl;

    //// Print the elements of the LJai tensors
    //for (const auto & entry : LJai_map) {
    //    const auto & key = entry.first;
    //    const TiledCholFacJJbbjj & tensor = *entry.second;
    //    std::cout << "\nLJai[" << key.first << ", " << key.second << "]: " << std::endl;
    //    tensor.print_elements();
    //}

    // get lambda function to evaluate TEI blocks that are amenable to sum_J LJbj LJck
    auto eval_via_LJbj_LJck = [&](const std::string & code, const size_t nelem, double * output) {
        const TiledCholFacJJbbjj & LJbj = *LJai_map.at(std::make_pair(code.at(0), code.at(1)));
        const TiledCholFacJJbbjj & LJck = *LJai_map.at(std::make_pair(code.at(2), code.at(3)));
        if ( nelem != LJbj.nbmo() * LJbj.njmo() * LJck.nbmo() * LJck.njmo() ) {
            const int el = __LINE__ - 1;
            std::cerr << "error in tiled_ao2mo_loc_and_o1 on line " << el << ": mismatch with nelem" << std::endl;
            throw std::runtime_error("error in tiled_ao2mo_loc_and_o1: mismatch with nelem");
        }
        LJbj.compute_mo_tei_slice(LJck, output);
    };

    // get lambda function to evaluate TEI blocks that are best done by sum_x ( sum_J LJbj LJxk ) Cxc
    auto eval_via_LJbj_LJxk_Cxc = [&](const std::string & code, const size_t nelem, double * output) {
        const TiledCholFacJJbbjj & LJbj = *LJai_map.at(std::make_pair(code.at(0), code.at(1)));
        const TiledCholFacJJxxjj & LJxk = *LJxj_ptr;
        const std::vector<double> & Cxc = *setup_mocoeff_vector(code.at(2));
        if ( nelem != LJbj.nbmo() * LJbj.njmo() * LJxk.nmo() * (Cxc.size() / nao) ) {
            const int el = __LINE__ - 1;
            std::cerr << "error in tiled_ao2mo_loc_and_o1 on line " << el << ": mismatch with nelem" << std::endl;
            throw std::runtime_error("error in tiled_ao2mo_loc_and_o1: mismatch with nelem");
        }
        if ( code.at(3) != lc ) {
            const int el = __LINE__ - 1;
            std::cerr << "error in tiled_ao2mo_loc_and_o1 on line " << el << ": code " << code << " not appropriate" << std::endl;
            throw std::runtime_error("error in tiled_ao2mo_loc_and_o1: code not appropriate");
        }
        LJbj.compute_mo_tei_slice(LJxk, Cxc, output);
    };

    //std::cout << "STATUS CHECK: about to evaluate the TEI blocks" << std::endl;

    // evaluate the two-electron integral blocks
    for ( IntegralBlock & block : output_blocks ) {
        if (    code_is_1L1L(block.code) || code_is_N11L(block.code) || code_is_111L(block.code)
             || code_is_N1N1(block.code) || code_is_N111(block.code) || code_is_1111(block.code) ) {
            LJbj_LJck_timer.toggle();
            //std::cout << "STATUS CHECK: about to call eval_via_LJbj_LJck" << std::endl;
            eval_via_LJbj_LJck(block.code, block.nelem(), block.data);
            //std::cout << "STATUS CHECK: finished calling eval_via_LJbj_LJck" << std::endl;
            LJbj_LJck_timer.toggle();
        } else if ( code_is_1LNL(block.code) || code_is_N1NL(block.code) || code_is_11NL(block.code) ) {
            LJbj_LJxk_Cxc_timer.toggle();
            //std::cout << "STATUS CHECK: about to call eval_via_LJbj_LJxk_Cxc" << std::endl;
            eval_via_LJbj_LJxk_Cxc(block.code, block.nelem(), block.data);
            //std::cout << "STATUS CHECK: finished calling eval_via_LJbj_LJxk_Cxc" << std::endl;
            LJbj_LJxk_Cxc_timer.toggle();
        } else {
            const int el = __LINE__ - 1;
            std::cerr << "error in tiled_ao2mo_loc_and_o1 on line " << el << ": code " << block.code << " not recognized" << std::endl;
            throw std::runtime_error("error in tiled_ao2mo_loc_and_o1: code not recognized");
        }
    }

    //std::cout << "STATUS CHECK: evaluated TEI blocks" << std::endl << std::endl;

    // undo the transpositions to get the integrals in the requested order
    {
        undo_trans_timer.toggle();
        const size_t max_dv_size = std::accumulate(output_blocks.begin(), output_blocks.end(), size_t(0),
                                                   [](size_t a, const IntegralBlock & b) { return std::max(a, b.nelem()); });
        std::vector<double> transposition_work_vec(max_dv_size, 0.0);
        for (IntegralBlock & block : output_blocks) {
            block.undo_transposition(transposition_work_vec);
        }
        undo_trans_timer.toggle();
    }

}

} // end namespace sgchol
