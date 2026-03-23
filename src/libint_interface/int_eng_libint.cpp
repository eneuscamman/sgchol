#include <cstdlib>
#include <utility>
#include <string>
#include <sstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <vector>
#include <exception>
#include <stdexcept>
#include <omp.h>
#include "int_eng_libint.hpp"
#include "li_interface.hpp"

#include <libint2.hpp>

namespace sgchol {

    namespace libint_detail {

        // counter to ensure only one IntEngineLibint object exists at a time
        static int IntEngineLibint_count = 0; // in this context, static means the variable is only visible in this cpp file

//        /**
//         * @class LibintFinalizer
//         * @brief Takes care of finalizing libint when the program ends.
//         */
//        class LibintFinalizer {
//
//            public:
//
//                static bool libint_initialized;
//
//                ~LibintFinalizer() {
//                    if ( libint_initialized ) {
//                        try {
//                            std::cout << "\nPerforming libint finalization..." << std::endl;
//                            libint2::finalize();
//                            std::cout << "libint finalization complete." << std::endl;
//                        } catch (const std::exception & e) {
//                            std::cerr << "Exception thrown in LibintFinalizer destructor while finalizing libint. " << std::endl;
//                            std::cerr << "Error message was: " << e.what() << std::endl;
//                            std::exit(EXIT_FAILURE);
//                        }
//                    }
//                }
//
//        };
//
//        bool LibintFinalizer::libint_initialized = false;
//
//        // When the program ends, this object will be destroyed
//        // and its destructor will finalize libint if necessary.
//        LibintFinalizer libint_finalizer;

    }

}

struct sgchol::IntEngineLibint::IEData {
    std::unique_ptr<libint2::BasisSet> basis_ptr;
    size_t nshell;
    size_t nao;
    std::vector<size_t> aos_in_shell;
    std::vector<std::unique_ptr<libint2::Engine> > eri_engines;
};

sgchol::IntEngineLibint::IntEngineLibint(const std::string & xyz, const std::string & basis)
    : x( new IEData )
{

    // ensure that this is not being called from a thread
    if ( omp_in_parallel() ) {
        std::cerr << "Error: IntEngineLibint constructor called from a parallel region" << std::endl;
        throw std::runtime_error("IntEngineLibint constructor called from a parallel region");
    }
    
    // ensure that only one IntEngineLibint object exists at a time
    if ( sgchol::libint_detail::IntEngineLibint_count != 0 ) {
        std::cerr << "Error: only one IntEngineLibint object should exist at a time" << std::endl;
        throw std::runtime_error("Only one IntEngineLibint object should exist at a time");
    }
    sgchol::libint_detail::IntEngineLibint_count += 1;

    //// initialize libint if necessary
    //if ( ! sgchol::libint_detail::LibintFinalizer::libint_initialized ) {
    //    libint2::initialize();
    //    sgchol::libint_detail::LibintFinalizer::libint_initialized = true;
    //}

    // initialize libint
    libint2::initialize();

    //std::cout << "Initializing libint engine with xyz = " << xyz << " and basis = " << basis << std::endl;

    // create the libint basis set
    {
        std::stringstream xyz_ss(xyz);
        x->basis_ptr.reset( new libint2::BasisSet(basis, libint2::read_dotxyz(xyz_ss)) );
    }
    const libint2::BasisSet & bs = *x->basis_ptr;

    // set the number of shells
    x->nshell = bs.size();

    // determine how many AOs are in each shell and the total number of AOs
    x->nao = 0;
    x->aos_in_shell.reserve(x->nshell);
    for ( const auto & s : bs ) {
        x->aos_in_shell.push_back(s.size());
        x->nao += s.size();
    }

    // Resize the vector of libint engines to be ready for one engine per thread,
    // but don't initialize them yet.
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthread = omp_get_num_threads();
        if ( tid == 0 ) {
            x->eri_engines.resize(nthread);
        }
    }

}

// destructor can now be defined as we have now defined IEData
sgchol::IntEngineLibint::~IntEngineLibint() {

    // Note the use of std::exit here to avoid throwing exceptions from within a destructor,
    // which in some cases can lead to undefined behavior.

    // ensure that this is not being called from a thread
    if ( omp_in_parallel() ) {
        std::cerr << "Error: IntEngineLibint destructor called from a parallel region" << std::endl;
        std::exit(EXIT_FAILURE);
    }
    
    // ensure this is the only IntEngineLibint object
    if ( sgchol::libint_detail::IntEngineLibint_count != 1 ) {
        std::cerr << "Error: IntEngineLibint destructor found that count for IntEngineLibint != 1" << std::endl;
        std::exit(EXIT_FAILURE);
    }
    sgchol::libint_detail::IntEngineLibint_count -= 1;

    // destroy the IEData object (which will destroy the libint basis set and engine objects)
    x.reset();

    // finalize libint
    try {
        std::cout << "\nPerforming libint finalization..." << std::endl;
        libint2::finalize();
        std::cout << "libint finalization complete." << std::endl;
    } catch (const std::exception & e) {
        std::cerr << "Exception thrown while finalizing libint. " << std::endl;
        std::cerr << "Error message was: " << e.what() << std::endl;
        std::exit(EXIT_FAILURE);
    }

}

/**
 * @brief Returns the number of shells.
 * @return The number of shells.
 */
size_t sgchol::IntEngineLibint::nshell() {
    return x->nshell;
}

/**
 * @brief Returns the number of atomic orbitals in shell s.
 * @param s The shell index (0-based).
 * @return The number of atomic orbitals in shell s.
 */
size_t sgchol::IntEngineLibint::aos_in_shell(const size_t s) {
    return x->aos_in_shell.at(s);
}

void sgchol::IntEngineLibint::initialize_for_thread(const int tid) {

    if ( x->eri_engines.at(tid) ) {
        #pragma omp critical
        {
            std::cerr << "Thread " << tid << " already has an initialized libint engine" << std::endl;
            throw std::runtime_error("Thread already has an initialized libint engine");
        }
    }

    x->eri_engines.at(tid).reset( new libint2::Engine(libint2::Operator::coulomb,
                                                      x->basis_ptr->max_nprim(),
                                                      x->basis_ptr->max_l())
                                );

}

void sgchol::IntEngineLibint::finalize_for_thread(const int tid) {

    if ( ! x->eri_engines.at(tid) ) {
        #pragma omp critical
        {
            std::cerr << "Thread " << tid << " does not have an initialized libint engine" << std::endl;
            throw std::runtime_error("Thread does not have an initialized libint engine");
        }
    }

    x->eri_engines.at(tid).reset();

}

void sgchol::IntEngineLibint::fill_block(const size_t s0,
                                         const size_t s1,
                                         const size_t s2,
                                         const size_t s3,
                                         std::vector<double> & integrals) {

    // get the thread id
    const int tid = omp_get_thread_num();

    // check that there is an engine ready for this thread
    bool ready_for_thread = true;
    if ( x->eri_engines.size() <= tid ) {
        ready_for_thread = false;
    } else {
        if ( ! x->eri_engines.at(tid) )
            ready_for_thread = false;
    }
    if ( ! ready_for_thread ) {
        #pragma omp critical
        {
            std::cerr << "Error in IntEngineLibint::fill_block: no engine is ready for thread " << tid << std::endl;
            throw std::runtime_error("Error in IntEngineLibint::fill_block: no engine is ready for this thread");
        }
    }

    // get a reference to the libint engine to use
    libint2::Engine & engine = *x->eri_engines.at(tid);

    // get a reference to the libint basis set
    const libint2::BasisSet & bs = *x->basis_ptr;

    // get the number of integrals in this shell set
    const size_t nints = bs[s0].size() * bs[s1].size() * bs[s2].size() * bs[s3].size();

    // ensure the output vector is large enough
    if ( integrals.size() < nints ) {
        integrals.resize(nints);
    }

    // Get a reference that will help us access the computed integrals.
    const auto & buf_vec = engine.results(); // const auto & is very important!

    // evaluate the block of integrals
    engine.compute(bs[s0], bs[s1], bs[s2], bs[s3]);

    // get the location of the computed integrals
    auto ints_shellset = buf_vec[0];

    // Libint sets ints_shellset to nullptr if the entire shell-set was screened out.
    // If that happens, then we simply fill the output with zeros and return.
    if (ints_shellset == nullptr) {
        std::fill(integrals.begin(), integrals.begin() + nints, 0.0);
        return;
    }

    // copy the integrals into the output vector
    const size_t n0 = bs[s0].size();
    const size_t n1 = bs[s1].size();
    const size_t n2 = bs[s2].size();
    const size_t n3 = bs[s3].size();
    size_t a = 0;
    for (size_t i3 = 0; i3 < n3; ++i3) {
        for (size_t i2 = 0; i2 < n2; ++i2) {
            for (size_t i1 = 0; i1 < n1; ++i1) {
                for (size_t i0 = 0; i0 < n0; ++i0) {
                    //const size_t a = i0 + n0 * (i1 + n1 * (i2 + n2 * i3));
                    const size_t b = i3 + n3 * (i2 + n2 * (i1 + n1 * i0));
                    integrals[a++] = ints_shellset[b];
                }
            }
        }
    }
    if ( a != nints ) {
        #pragma omp critical
        {
            std::cerr << "Error in IntEngineLibint::fill_block: a != nints" << std::endl;
            throw std::runtime_error("Error in IntEngineLibint::fill_block: a != nints");
        }
    }

}
