#ifndef SGCHOLESKY_LIBINT_INTERFACE_INT_ENGINE_LIBINT_HPP
#define SGCHOLESKY_LIBINT_INTERFACE_INT_ENGINE_LIBINT_HPP

#include <string>
#include <memory>
#include <vector>
#include "../int_engine_base.hpp"

namespace sgchol {

class IntEngineLibint : public IntEngineBase {

    public:

        IntEngineLibint(const std::string & xyz, const std::string & basis);

        // copy construction not allowed
        IntEngineLibint(const IntEngineLibint &) = delete;
        
        // assignment not allowed
        IntEngineLibint & operator=(const IntEngineLibint &) = delete;
        
        // move construction not allowed
        IntEngineLibint(IntEngineLibint &&) = delete;
        
        // move assignment not allowed
        IntEngineLibint & operator=(IntEngineLibint &&) = delete;

        // destructor (need to wait to define destructor until after IEData is defined in the .cpp file)
        ~IntEngineLibint();

        size_t nshell() override;
        size_t aos_in_shell(const size_t s) override;
        void fill_block(const size_t p, const size_t q, const size_t r, const size_t s, std::vector<double> & integrals) override;
        void initialize_for_thread(const int tid) override;
        void finalize_for_thread(const int tid) override;

    private:
    
        struct IEData;
        std::unique_ptr<IEData> x;

};

} // end namespace sgchol

#endif