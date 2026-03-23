#include <cstdlib>
#include <iostream>
#include <fstream>
#include <exception>
#include <stdexcept>
#include <memory>
#include <sstream>
#include <stdio.h>
#include "python_stuff.hpp"
#include "scratch_handling.hpp"

namespace sgchol {

    namespace scr_detail {

        void delete_scratch_dir();

        class ScratchDeletionHelper {
        public:
            ~ScratchDeletionHelper() {
                sgchol::scr_detail::delete_scratch_dir();
            }
        };

        /**
         * @brief Object to help delete the scratch directory when the program exits.
         * 
         * When program exits, this smart pointer will be destroyed
         * and, if it points to an object, that object's
         * destructor will delete the scratch directory.
         */
        std::unique_ptr<ScratchDeletionHelper> scratch_deletion_helper_ptr;

    } // end namespace scr_detail

} // end namespace sgchol

/**
 * @brief Prepares the scratch directory for use.
 * 
 * This function deletes the existing scratch directory, if it exists, and then creates a new one using a Python script.
 * If the creation of the scratch directory fails, an error is thrown.
 * 
 * @throws std::runtime_error if the creation of the scratch directory fails.
 */
void sgchol::prepare_scratch_dir() {

  // delete the scratch directory if it exists
  sgchol::scr_detail::scratch_deletion_helper_ptr.reset();

  // get the path to the python executable
  const std::string pyexe = sgchol::python_executable_str();
  
  // get the path to the script that creates the scratch directory
  const std::string script_path = sgchol::script_for_make_scratch_dir();
  
  // run the script to create the scratch directory
  const int ret = std::system( (pyexe + " " + script_path).c_str() );
  const int ec = WEXITSTATUS(ret);
  
  // if the script failed, that's an error
  if ( ec != 0 ) {
    std::cerr << "failed to create the scratch directory" << std::endl;
    throw std::runtime_error("failed to create the scratch directory");
  }

  // set up to delete the scratch directory later
  sgchol::scr_detail::scratch_deletion_helper_ptr.reset(new sgchol::scr_detail::ScratchDeletionHelper());

}

/**
 * @brief Deletes the scratch directory.
 *
 * This function is responsible for deleting the scratch directory used by the sgchol library.
 * It removes all the files and subdirectories within the scratch directory
 * and then deletes the scratch directory itself.
 *
 * @throws std::runtime_error if there is a problem deleting the scratch directory.
 */
void sgchol::scr_detail::delete_scratch_dir() {

  // get the path to the python executable
  const std::string pyexe = sgchol::python_executable_str();
  
  // get the path to the script that deletes the scratch directory
  const std::string script_path = sgchol::script_for_rm_scratch_dir();
  
  // run the script to remove the scratch directory
  const int ret = std::system( (pyexe + " " + script_path).c_str() );
  const int ec = WEXITSTATUS(ret);
  
  // if the script failed, that's an error
  if ( ec != 0 ) {
    std::cerr << "failed to delete the scratch directory" << std::endl;
    throw std::runtime_error("failed to delete the scratch directory");
  }

}

void sgchol::delete_scratch_files(const std::vector<std::string> & filenames) {

    // nothing to do if there are no files to delete
    if (filenames.size() == 0) {
      return;
    }

    // get a colon-separated list of filenames
    std::stringstream ss;
    for (size_t i = 0; i < filenames.size(); i++) {
      if (i > 0) {
        ss << ":";
      }
      ss << filenames.at(i);
    }
    const std::string colon_separated = ss.str();
  
    // get the path to the python executable
    const std::string pyexe = sgchol::python_executable_str();
    
    // get the path to the script that deletes scratch files
    const std::string script_path = sgchol::script_for_rm_scratch_files();
    
    // run the script to remove the scratch files
    const int ret = std::system( (pyexe + " " + script_path + " " + colon_separated).c_str() );
    const int ec = WEXITSTATUS(ret);
    
    // if the script failed, that's an error
    if ( ec != 0 ) {
      std::cerr << "failed to delete at least some of the requested scratch files:" << std::endl;
      for (size_t i = 0; i < filenames.size(); i++) {
        std::cerr << "  " << filenames.at(i) << std::endl;
      }
      throw std::runtime_error("failed to delete at least some of the requested scratch files");
    }

}

void sgchol::delete_scratch_file(const std::string & filename) {
  std::vector<std::string> filenames;
  filenames.push_back(filename);
  delete_scratch_files(filenames);
}

namespace sgchol {

    namespace scr_detail {

      /**
       * @brief Writes data to a scratch file.
       * 
       * This function writes data to the specified binary file in the scratch directory,
       * overwriting any existing contents.
       * It first puts the number of data elements in the supplied vector into the file,
       * and then writes the actual data.
       * 
       * @tparam T The type of data elements.
       * @param filename The name of the scratch file to write to.
       * @param data The vector whose data will be written to the file.
       */
      template <typename T> void write_to_scratch(const std::string& filename, const std::vector<T>& data) {

        {
          // open the file in binary mode
          std::ofstream outfile(".sgchol_scratch/" + filename, std::ios::binary);

          // write number of data elements
          const size_t numElements = data.size();
          outfile.write((const char *)(&numElements), sizeof(size_t));
          //std::cout << "writing " << numElements << " elements to file " << filename << std::endl;

          // write the data
          if ( numElements > 0 ) {
            outfile.write((const char *)(data.data()), numElements * sizeof(T));
            //std::cout << "wrote   " << numElements << " elements to disk" << std::endl;
          }

          //outfile.close();
        }

        //std::ifstream infile;
        //infile.open(".sgchol_scratch/" + filename, std::ios::binary);
        //long check;
        //infile.read((char *)(&check), sizeof(long));
        //std::cout << "immediately read back " << check << " elements from file " << filename << std::endl;
        //infile.close();

        //throw std::runtime_error("stopping here to inspect");

      }

      /**
       * @brief Reads data from a scratch file.
       * 
       * This function reads data from the specified binary file in the scratch directory.
       * It first reads the number of data elements, then resizes the vector to hold the data,
       * and finally reads the actual data into the vector.
       * 
       * @tparam T The type of data elements.
       * @param filename The name of the scratch file to read from.
       * @param data The vector to store the read data.
       */
      template <typename T> void read_from_scratch(const std::string& filename, std::vector<T>& data) {

        // open the file in binary mode
        std::ifstream infile(".sgchol_scratch/" + filename, std::ios::binary);

        // read the number of data elements
        size_t numElements;
        infile.read((char *)(&numElements), sizeof(size_t));
        //std::cout << "reading " << numElements << " elements from file " << filename << std::endl;

        // resize the vector to hold the data
        data.resize(numElements);

        // read the data
        if (numElements > 0) {
          infile.read((char *)(data.data()), numElements * sizeof(T));
        }

        //infile.close();

      }
      

    } // end namespace scr_detail

} // end namespace sgchol

void sgchol::write_to_scratch(const std::string& filename, const std::vector<double>& data) {
  sgchol::scr_detail::write_to_scratch(filename, data);
}

void sgchol::write_to_scratch(const std::string& filename, const std::vector<size_t>& data) {
  sgchol::scr_detail::write_to_scratch(filename, data);
}

void sgchol::read_from_scratch(const std::string& filename, std::vector<double>& data) {
  sgchol::scr_detail::read_from_scratch(filename, data);
}

void sgchol::read_from_scratch(const std::string& filename, std::vector<size_t>& data) {
  sgchol::scr_detail::read_from_scratch(filename, data);
}