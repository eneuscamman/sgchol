#include <string>
#include <memory>
#include "int_eng_libint.hpp"

namespace sgchol {

/**
 * @brief Constructs a libint integral engine object and returns a shared pointer that owns it.
 * 
 * @param xyz The string specifying the molecular geometry in libint geometry file format.
 * @param basis The AO basis set to use.
 * @return The libint-based integral engine object inside a shared base class pointer.
 */
std::shared_ptr<IntEngineBase> get_libint_int_engine(const std::string & xyz, const std::string & basis) {
    std::shared_ptr<IntEngineBase> ret;
    ret.reset( new IntEngineLibint(xyz, basis) );
    return ret;
}

} // end namespace sgchol