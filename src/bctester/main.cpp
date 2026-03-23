#include <cstdlib>
#include <string>
#include <sstream>
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <exception>
#include <stdexcept>
#include "../libint_interface/li_interface.hpp"
#include "../batched_cholesky.hpp"
#include "../timers.hpp"
#include "../tiled_cf.hpp"
#include "../element_handling.hpp"

void print_usage() {
    std::cerr << "Usage: bctester <basis> <xyz_file>" << std::endl;
    std::cerr << "Optional arguments: -nocheck" << std::endl;
}

int main(int argc, char* argv[]) {

    if (argc < 2) {
        print_usage();
        return EXIT_FAILURE;
    }

    // parse the command line arguments
    const std::string nocheck_option("-nocheck");
    bool check = true;
    std::string basis;
    const char * xyzfile = nullptr;
    for (int i = 1; i < argc; i++) {
        const std::string arg(argv[i]);
        if (arg == nocheck_option) {
            check = false;
        } else if (basis.empty()) {
            basis = arg;
        } else if (xyzfile == nullptr) {
            xyzfile = argv[i];
        } else {
            print_usage();
            return EXIT_FAILURE;
        }
    }
    if (xyzfile == nullptr || basis.empty()) {
        print_usage();
        return EXIT_FAILURE;
    }

    // Read XYZ file
    std::string xyz;
    {
        std::ifstream infile(xyzfile);
        if (!infile) {
            std::cerr << "Failed to open XYZ file: " << argv[1] << std::endl;
            return EXIT_FAILURE;
        }
        std::string line;
        while (std::getline(infile, line)) {
            xyz = xyz + line + "\n";
        }
    }
    const std::string xyz_pyscf_format = sgchol::xyz_file_str_to_pyscf_xyz(xyz);

    // prepare some timers
    sgchol::PrintOnDestructTimer Kmat_timer("compute Kmat");
    sgchol::PrintOnDestructTimer tileJxj_timer("prepare tiled LJxj");
    sgchol::PrintOnDestructTimer tileJxy_timer("prepare tiled LJxy");
    sgchol::PrintOnDestructTimer bc_timer("compute batched cholesky");
    sgchol::PrintOnDestructTimer ie_timer("initialize integral engine");

    // get integral engine
    ie_timer.toggle();
    auto ie = sgchol::get_libint_int_engine(xyz, basis);
    ie_timer.toggle();

    // perform batched cholesky decomposition of the ERIs
    bc_timer.toggle();
    const bool verbose = false;
    const double tol = 1.0e-6;
    auto fac = sgchol::batched_chol(ie.get(), tol, verbose);
    bc_timer.toggle();

    // organize the cholesky factors into the tiled LJxy format
    tileJxy_timer.toggle();
    sgchol::TiledCholFacJxy LJxy(fac, xyz_pyscf_format, basis);
    tileJxy_timer.toggle();

    // try loading in MO coefficients and transforming LJxy, Cyj -> LJxj
    bool have_mo_coeff = false;
    std::vector<double> loc_mo_coeff;
    try {
        std::ifstream nfile("norb_nums.txt");
        if (!nfile) {
            throw std::runtime_error("Failed to open norb_nums.txt");
        }
        double noccd;
        nfile >> noccd;
        nfile >> noccd;
        const size_t nocc = size_t(noccd + 0.1);
        std::ifstream infile("loc_mo_coeff.txt");
        if (!infile) {
            throw std::runtime_error("Failed to open loc_mo_coeff.txt");
        }
        std::string line;
        long long nmo = -1;
        std::vector<double> loc_mo_coeff_t;
        while (std::getline(infile, line)) {
            std::stringstream ss(line);
            std::string word;
            size_t nword = 0;
            while (ss >> std::ws >> word) {
                nword++;
                loc_mo_coeff_t.push_back(std::stod(word));
            }
            if ( nmo >= 0 && nword != nmo ) {
                throw std::runtime_error("MO coeff file lines are not all the same length.");
            }
            nmo = nword;
            if (nocc > nmo) {
                throw std::runtime_error("Number of occupied MOs is greater than number of MOs.");
            }
        }
        if (loc_mo_coeff_t.size() != nmo * fac.nao) {
            std::cerr << "read the wrong number of MO coeffs: " << loc_mo_coeff_t.size() << std::endl;
            std::cerr << "nao = " << fac.nao << std::endl;
            std::cerr << "nmo = " << nmo << std::endl;
            throw std::runtime_error("problem with the number of elements in the MO coeff file");
        }
        loc_mo_coeff.resize(fac.nao * nocc);
        for (size_t p = 0; p < fac.nao; p++) {
            for (size_t i = 0; i < nocc; i++) {
                loc_mo_coeff.at(p + i*fac.nao) = loc_mo_coeff_t.at(i + p*nmo);
            }
        }
        have_mo_coeff = true;
    } catch (std::exception & e) {
        std::cout << "\nSomething went wrong reading in MO coefficients.  Skipping this part." << std::endl;
    }
    if (have_mo_coeff) {
        tileJxj_timer.toggle();
        sgchol::TiledCholFacJxj LJxj(LJxy, loc_mo_coeff);
        tileJxj_timer.toggle();
        std::vector<double> Kmat(fac.nao * fac.nao);
        Kmat_timer.toggle();
        LJxj.evaluate_exchange_matrix_K(fac.nao, Kmat.data());
        Kmat_timer.toggle();
    }

    // if requested, check the result
    if (check) {

        std::vector<double> eris_from_fac;
        fac.build_dense_4index_eris(eris_from_fac);

        std::vector<double> eris_from_ie;
        ie->initialize_for_all_threads();
        sgchol::fill_dense_4index_eris(ie.get(), eris_from_ie);
        ie->finalize_for_all_threads();

        if ( eris_from_fac.size() != eris_from_ie.size() || eris_from_fac.size() < 1 ) {
            std::cerr << "ERROR: The number of ERIs from the batched cholesky factorization is wrong." << std::endl;
            return EXIT_FAILURE;
        }

        for (size_t i = 0; i < eris_from_fac.size(); i++) {
            const double diff = std::abs(eris_from_fac[i] - eris_from_ie[i]);
            if ( diff > tol ) {
                std::cerr << "ERROR: the " << i << "th ERI is outside of tolerance with error " << diff << std::endl;
                return EXIT_FAILURE;
            }
        }

        std::cout << "\nAll ERIs are within tolerance." << std::endl;

    } else {
        std::cout << "\nERI check skipped." << std::endl;
    }

    return EXIT_SUCCESS;

}
