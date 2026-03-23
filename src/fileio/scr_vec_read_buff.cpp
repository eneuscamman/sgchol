#include <iostream>
#include <iomanip>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>
#include <fstream>
#include <algorithm>
#include "scr_vec_read_buff.hpp"
#include "scratch_handling.hpp"

namespace sgchol {

/**
 * @brief Construct a ScratchVectorReadBuffer object.
 * @param filename The name of the file containing the vector data.
 */
template <typename T>
ScratchVectorReadBuffer<T>::ScratchVectorReadBuffer(const std::string & filename)
: fname(filename), n(0), nread(0), nleft(0) {

    // ensure the file name makes sense
    verify_file_name_extension(fname);

    // open the file
    f = std::make_unique<std::ifstream>(".sgchol_scratch/" + fname, std::ios::binary);
    if ( !f->is_open() ) {
        std::cerr << "ScratchVectorReadBuffer failed to open file " << fname << std::endl;
        throw std::runtime_error("ScratchVectorReadBuffer failed to open file " + fname);
    }

    // read the size of the vector
    f->read(reinterpret_cast<char*>(&n), sizeof(size_t));
    if ( f->fail() ) {
        std::cerr << "ScratchVectorReadBuffer failed to read size of vector from file \"" << fname << "\"" << std::endl;
        throw std::runtime_error("ScratchVectorReadBuffer failed to read size of vector from the file");
    }
    nleft = n;

    // check that we don't reach the end of the file prematurely
    if ( n > 0 && f->eof() ) {
        std::cerr << "ScratchVectorReadBuffer: reached end of file \"" << fname << "\" before reading any vector data" << std::endl;
        throw std::runtime_error("ScratchVectorReadBuffer: reached end of file before reading any vector data");
    }

}

/**
 * @brief Return the length of the vector in the file.
 */
template <typename T>
size_t ScratchVectorReadBuffer<T>::size() const {
    return n;
}

/**
 * @brief Tell whether there are more vector elements to read from the file.
 */
template <typename T>
bool ScratchVectorReadBuffer<T>::more_to_read() const {
    return nleft > 0;
}

/**
 * @brief Read the next chunk of vector elements from the file into the buffer.
 *
 *  We read at most buff.size() elements from the file into the buffer.
 *  If the file has fewer than buff.size() elements left to read, we read
 *  only the remaining elements.
 *
 * @param buff The buffer to read the vector elements into.
 * @return The number of elements read into the buffer.
 */
template <typename T>
size_t ScratchVectorReadBuffer<T>::read_into_buffer(std::vector<T> & buff) {

    // don't read anything if there's nothing left to read
    if ( nleft == 0 ) {
        return 0;
    }

    // get the number of elements to read
    const size_t n_to_read = std::min(nleft, buff.size());

    // read the vector data
    f->read(reinterpret_cast<char*>(buff.data()), n_to_read * sizeof(T));
    if ( f->fail() ) {
        std::cerr << "ScratchVectorReadBuffer: failed to read vector data from file \"" << fname << "\"" << std::endl;
        throw std::runtime_error("ScratchVectorReadBuffer: failed to read vector data from the file");
    }

    // update the number of elements read and left to read
    nread += n_to_read;
    nleft -= n_to_read;

    return n_to_read;

}

/**
 * @brief Check that the file name has the correct extension.
 * @param filename The file name to check.
 */
template <typename T>
void ScratchVectorReadBuffer<T>::verify_file_name_extension(const std::string & filename) const {
    
    // check if the file name is even long enough
    if ( filename.size() < 13 ) {
        std::cerr << "ScratchVectorReadBuffer: file name \"" << filename << "\" is too short" << std::endl;
        throw std::runtime_error("ScratchVectorReadBuffer: file name is too short");
    }

    // check if the last 12 characters are ".sgchol_data"
    if ( filename.substr(filename.size() - 12) != ".sgchol_data" ) {
        std::cerr << "ScratchVectorReadBuffer: file name \"" << filename << "\" does not end with \".sgchol_data\"" << std::endl;
        throw std::runtime_error("ScratchVectorReadBuffer: file name does not end with \".sgchol_data\"");
    }

}

// now instantiate the template class for double and size_t
template class ScratchVectorReadBuffer<double>;
template class ScratchVectorReadBuffer<size_t>;

} // end namespace sgchol
