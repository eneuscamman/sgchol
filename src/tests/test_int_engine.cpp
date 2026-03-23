#include <cassert>
#include <memory>
#include <omp.h>
#include "int_engine_test.hpp"

void test_get_ao_to_shell_map(sgchol::IntEngineBase * ie) {

    // Get the mapping of AOs to shells
    const auto ao2s = ie->get_ao_to_shell_map();

    // Verify the result
    std::vector<size_t> correct = {0, 1, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 5, 5, 6, 7, 8, 8, 8, 9, 10, 11, 11, 11};
    assert(ao2s.size() == correct.size());
    for (size_t i = 0; i < correct.size(); i++) {
        assert(ao2s.at(i) == correct.at(i));
    }

    // Print a success message
    std::cout << "get_ao_to_shell_map test passed!" << std::endl;

}

void test_get_shell_starts_and_stops(sgchol::IntEngineBase * ie) {

    // Get the shell starts and stops
    std::vector<size_t> starts, stops;
    ie->get_shell_starts_and_stops(starts, stops);

    // Verify the result
    std::vector<size_t> correct_starts = {0, 1, 2, 3, 6,  9, 14, 15, 16, 19, 20, 21};
    std::vector<size_t>  correct_stops = {1, 2, 3, 6, 9, 14, 15, 16, 19, 20, 21, 24};
    assert(starts.size() == correct_starts.size());
    assert( stops.size() ==  correct_stops.size());
    for (size_t i = 0; i < correct_starts.size(); i++) {
        assert(starts.at(i) == correct_starts.at(i));
        assert( stops.at(i) ==  correct_stops.at(i));
    }

    // Print a success message
    std::cout << "get_shell_starts_and_stops test passed!" << std::endl;

}


int main(int argc, char ** argv) {

    assert(argc == 2);

    // Prepare the test integral engine by reading in the two-electron integrals
    // from the file provided as the first command-line argument.
    std::shared_ptr<sgchol::IntEngineBase> ieptr( new sgchol::tests::IntEngineTest(argv[1]) );

    assert(ieptr->nao() == 24);
    std::cout << "nao test passed!" << std::endl;
    test_get_ao_to_shell_map(ieptr.get());
    test_get_shell_starts_and_stops(ieptr.get());

    {
        std::vector<double> temp_integrals;
        ieptr->fill_block(0, 1, 7, 11, temp_integrals);
    }

    omp_set_num_threads(4);
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        ieptr->initialize_for_thread(tid);
        #pragma omp critical
        {
            std::cout << "Thread " << tid << " of " << omp_get_num_threads() << std::endl;
        }
        ieptr->finalize_for_thread(tid);
    }

    // ensure that the base class pointer can be deleted successfully
    std::cout << "Checking that base class pointer can be deleted." << std::endl;
    sgchol::IntEngineBase * ieptr2 = new sgchol::tests::IntEngineTest(argv[1]);
    delete ieptr2;
    std::cout << "Base class pointer was deleted successfully!" << std::endl;

    return 0;

}