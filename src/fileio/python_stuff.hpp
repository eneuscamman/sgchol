#ifndef SGCHOLESKY_FILEIO_PYTHON_STUFF_HPP
#define SGCHOLESKY_FILEIO_PYTHON_STUFF_HPP

#include <string>

namespace sgchol {

    namespace script_finding {

        std::string find_script_in_install_or_build(const std::string& script_name);
        std::string script_install_dir();
        std::string script_build_dir();

    }

    std::string python_executable_str();
    std::string script_for_make_scratch_dir();
    std::string script_for_rm_scratch_dir();
    std::string script_for_rm_scratch_files();

}

#endif