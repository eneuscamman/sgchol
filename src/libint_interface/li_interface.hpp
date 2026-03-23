#ifndef SGCHOLESKY_LIBINT_INTERFACE_LI_INTERFACE_HPP
#define SGCHOLESKY_LIBINT_INTERFACE_LI_INTERFACE_HPP

#include <string>
#include <memory>
#include "../int_engine_base.hpp"

namespace sgchol {

std::shared_ptr<IntEngineBase> get_libint_int_engine(const std::string & xyz, const std::string & basis);

} // end namespace sgchol

#endif