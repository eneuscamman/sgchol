#include <cassert>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <exception>
#include <stdexcept>
#include <cmath>
#include <stdio.h>
#include "../fileio/python_stuff.hpp"
#include "../fileio/scratch_handling.hpp"

int main () {

    std::cout << "\nScript for creating scratch directory:" << std::endl
              << sgchol::script_for_make_scratch_dir() << std::endl;
    std::cout << "\nScript for deleting scratch directory:" << std::endl
              << sgchol::script_for_rm_scratch_dir() << std::endl;

    sgchol::prepare_scratch_dir();

    std::cout << "\nThis listing should show the scratch directory:\n" << std::endl;
    {
      const int ret = std::system("ls -a");
      const int ec = WEXITSTATUS(ret);
      if ( ec != 0 ) {
        std::cerr << "failed to  run \"ls -a\"" << std::endl;
        throw std::runtime_error("failed to  run \"ls -a\"");
      }
    }

    // test of whether we can write and read double vectors to and from the scratch directory
    {
        std::vector<double> test_data = {1.0, 2.0, 3.0, 2.0, 1.0};
        sgchol::write_to_scratch("test_data.sgchol_data", test_data);
        std::vector<double> read_data;
        sgchol::read_from_scratch("test_data.sgchol_data", read_data);
        assert(test_data.size() == read_data.size());
        for (size_t i = 0; i < test_data.size(); ++i) {
            assert(test_data.at(i) == read_data.at(i));
        }
    }
    std::cout << "\nWrite and read double vecs test passed!" << std::endl;

    // test of whether we can write and read size_t vectors to and from the scratch directory
    {
        std::vector<size_t> test_data = {1, 2, 3, 7, 12, 458, 0, 1};
        sgchol::write_to_scratch("test_data.sgchol_data", test_data);
        std::vector<size_t> read_data;
        sgchol::read_from_scratch("test_data.sgchol_data", read_data);
        assert(test_data.size() == read_data.size());
        for (size_t i = 0; i < test_data.size(); ++i) {
            assert(test_data.at(i) == read_data.at(i));
        }
    }
    std::cout << "\nWrite and read size_t vecs test passed!" << std::endl;

    std::cout << "\nFile IO tests passed!\n" << std::endl;

    return 0;

}
