#ifndef SGCHOLESKY_FILEIO_SCR_VEC_READ_BUFF_HPP
#define SGCHOLESKY_FILEIO_SCR_VEC_READ_BUFF_HPP

#include <cstdlib>
#include <string>
#include <vector>
#include <fstream>
#include <memory>

namespace sgchol {

template <typename T> class ScratchVectorReadBuffer {

    public:

        ScratchVectorReadBuffer(const std::string & filename);
        size_t size() const;
        bool more_to_read() const;
        size_t read_into_buffer(std::vector<T> & buff);

    private:

        std::string fname;
        std::unique_ptr<std::ifstream> f;
        size_t n;
        size_t nread;
        size_t nleft;

        void verify_file_name_extension(const std::string & filename) const;

};

} // end namespace sgchol

#endif