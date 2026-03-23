#ifndef SGCHOLESKY_FILEIO_SCRATCH_HANDLING_HPP
#define SGCHOLESKY_FILEIO_SCRATCH_HANDLING_HPP

#include <string>
#include <vector>
#include "scr_vec_read_buff.hpp"

namespace sgchol {

    void prepare_scratch_dir();
    void delete_scratch_file(const std::string& filename);
    void delete_scratch_files(const std::vector<std::string> & filenames);

    void write_to_scratch(const std::string& filename, const std::vector<double>& data);
    void write_to_scratch(const std::string& filename, const std::vector<size_t>& data);

    void read_from_scratch(const std::string& filename, std::vector<double>& data);
    void read_from_scratch(const std::string& filename, std::vector<size_t>& data);

}

#endif