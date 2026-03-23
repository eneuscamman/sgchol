#include <cassert>
#include <omp.h>
#include "int_engine_test.hpp"
#include "utilities_for_tests.hpp"
#include "../libint_interface/li_interface.hpp"
#include "../timers.hpp"
#include "../element_handling.hpp"

int main(int argc, char ** argv) {

    assert(argc == 2);

    // First test against the stored integrals
    {

        // Prepare the test integral engine by reading in the two-electron integrals
        // from the file provided as the first command-line argument.
        sgchol::tests::IntEngineTest ie_test(argv[1]);

        // Prepare the libint integral engine
        const std::string xyz = "3\n comment line\n O 0.0 0.0 0.0\n H 0.9 0.0 0.0\n H -0.1 0.9 0.0\n";
        const std::string basis = "cc-pVDZ";
        auto ie_libint = sgchol::get_libint_int_engine(xyz, basis);

        // get and check number of AOs
        const size_t nao = ie_libint->nao();
        assert(nao == ie_test.nao());

        // get and check number of shells
        const size_t nshell = ie_libint->nshell();
        assert(nshell == ie_test.nshell());

        // get and check number of atomic orbitals in each shell
        for (size_t s = 0; s < nshell; s++) {
        const size_t aos = ie_libint->aos_in_shell(s);
        assert(aos == ie_test.aos_in_shell(s));
        }

        // get and check shell starts and stops
        std::vector<size_t> sh_sta, sh_sto;
        ie_libint->get_shell_starts_and_stops(sh_sta, sh_sto);
        {
            std::vector<size_t> sh_sta_check, sh_sto_check;
            ie_test.get_shell_starts_and_stops(sh_sta_check, sh_sto_check);
            for (size_t s = 0; s < sh_sta_check.size(); s++) {
                assert(sh_sta.at(s) == sh_sta_check.at(s));
                assert(sh_sto.at(s) == sh_sto_check.at(s));
            }
        }

        // prepare for parallel computation
        #pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            ie_libint->initialize_for_thread(tid);
        }

        // prepare a timer for the ERI computation
        sgchol::PrintOnDestructTimer eri_timer("libint ERI evaluation");

        // evaluate the full ERI tensor
        eri_timer.toggle();
        std::vector<double> eris;
        sgchol::fill_dense_4index_eris(ie_libint.get(), eris);
        eri_timer.toggle();

        // check the computed integrals
        ie_test.verify_two_electron_integrals(eris, 1.0e-10);

        // finalize after parallel computation
        #pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            ie_libint->finalize_for_thread(tid);
        }

        std::cout << "Test of libint against stored integrals passed!\n" << std::endl;

    }

    // Test that segfault is avoided when libint screens out small integrals
    std::cout << "\nNow attempting libint test in which screening should occur..." << std::endl;
    {

        // Prepare the libint integral engine using a
        // geometry with two very far apart neon atoms
        // to ensure some integrals will get screened out.
        const std::string xyz = "2\n comment line\n Ne 0.0 0.0 0.0\n Ne 500.0 0.0 0.0\n";
        const std::string basis = "cc-pVDZ";
        auto ie_libint = sgchol::get_libint_int_engine(xyz, basis);

        // Evaluate integrals.
        // Assuming the fill_block function is implemented correctly,
        // this should not segfault.
        ie_libint->initialize_for_all_threads();
        std::vector<double> eris;
        sgchol::fill_dense_4index_eris(ie_libint.get(), eris);
        ie_libint->finalize_for_all_threads();

        std::cout << "Test of libint screening passed!\n" << std::endl;

    }

    // test that our system for tiling AOs is compatible with libint
    std::cout << "\nNow testing AO tiling for two water molecules..." << std::endl;
    {
        const std::string xyz("H 0.0 1.0 0.0; O 0.0 0.0 0.0; H 1.0 0.0 0.0; O 0.0 0.5 3.0; H 0.0 1.5 3.0; H 0.2 0.5 4.0;");
        const std::string basis("cc-pVDZ");
        auto ie_libint = sgchol::get_libint_int_engine(sgchol::pyscf_xyz_to_xyz_file_str(xyz), basis);
        const size_t nao = ie_libint->nao();
        const auto ao_tile_info = sgchol::get_ao_tile_groups(xyz, basis);
        std::vector<size_t> check_aos(nao, 0);
        std::vector<size_t> expected_order;
        for (size_t i = 0; i < 14; i++) {
            expected_order.push_back(i+5);
        }
        for (size_t i = 0; i < 5; i++) {
            expected_order.push_back(i);
        }
        for (size_t i = 0; i < 5; i++) {
            expected_order.push_back(i+14+5);
        }
        for (size_t i = 24; i < nao; i++) {
            expected_order.push_back(i);
        }
        size_t z = 0;
        for (const auto & tile_group : ao_tile_info) {
            for (const auto & p : tile_group) {
                for (size_t i = p.first; i < p.second; i++) {
                    assert( i == expected_order.at(z++) );
                    assert( check_aos.at(i) == 0 );
                    check_aos.at(i) = 1;
                }
            }
        }
        for ( auto x : check_aos ) {
            assert( x == 1 );
        }
        const auto ao2tg = sgchol::get_ao_to_tile_group_map(nao, ao_tile_info);
        std::vector<std::pair<size_t,size_t> > expected_ao2tg;
        for (size_t i = 0; i < 5; i++) {
            expected_ao2tg.push_back(std::make_pair(0, 14+i));
        }
        for (size_t i = 0; i < 14; i++) {
            expected_ao2tg.push_back(std::make_pair(0, i));
        }
        for (size_t i = 0; i < 5; i++) {
            expected_ao2tg.push_back(std::make_pair(0, 14+5+i));
        }
        for (size_t i = 24; i < nao; i++) {
            expected_ao2tg.push_back(std::make_pair(1, i-24));
        }
        assert( ao2tg.size() == nao );
        assert( expected_ao2tg.size() == nao );
        for (size_t i = 0; i < nao; i++) {
            assert( ao2tg.at(i) == expected_ao2tg.at(i) );
        }
        const auto ti2ao = sgchol::get_tile_index_to_ao_map(nao, ao_tile_info);
        z = 0;
        for (const auto & t : ti2ao) {
            for (const auto & i : t) {
                assert( i == expected_order.at(z++) );
            }
        }
        std::cout << "Test of AO tiling passed!\n" << std::endl;
    }

    std::cout << "\nNow testing back and forth conversion of xyz strings..." << std::endl;
    {

        std::string xyz1("Be 0.2 0.773e-4 0.0; H 26.721 0.0 1.0; H 1.0 0.30584 0.0;");
        std::string xyz2;

        xyz2 = sgchol::pyscf_xyz_to_xyz_file_str(xyz1);
        xyz2 = sgchol::xyz_file_str_to_pyscf_xyz(xyz2);

        std::cout << "\nxyz1:\n\n" << xyz1 << std::endl;
        std::cout << "\nxyz2:\n\n" << xyz2 << std::endl;

        std::vector<std::string> e1, e2;
        std::vector<double> pos1, pos2;
        sgchol::pyscf_xyz_to_elems_and_positions(xyz1, e1, pos1);
        sgchol::pyscf_xyz_to_elems_and_positions(xyz2, e2, pos2);
        assert( e1 == e2 );
        assert( pos1 == pos2 );

        std::cout << "\nTest of xyz conversion passed!\n" << std::endl;
    }

    return 0;

}