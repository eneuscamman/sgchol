#include <map>
#include <vector>
#include <utility>
#include <stdexcept>
#include <exception>
#include <iostream>
#include <iomanip>
#include <string>
#include <sstream>
#include <cctype>
#include "element_handling.hpp"

namespace sgchol {

namespace detail {

const std::map<std::string,double> element_to_z_map{
  std::make_pair(std::string("H"), double(1.0)),
  std::make_pair(std::string("He"), double(2.0)),
  std::make_pair(std::string("Li"), double(3.0)),
  std::make_pair(std::string("Be"), double(4.0)),
  std::make_pair(std::string("B"), double(5.0)),
  std::make_pair(std::string("C"), double(6.0)),
  std::make_pair(std::string("N"), double(7.0)),
  std::make_pair(std::string("O"), double(8.0)),
  std::make_pair(std::string("F"), double(9.0)),
  std::make_pair(std::string("Ne"), double(10.0)),
  std::make_pair(std::string("Na"), double(11.0)),
  std::make_pair(std::string("Mg"), double(12.0)),
  std::make_pair(std::string("Al"), double(13.0)),
  std::make_pair(std::string("Si"), double(14.0)),
  std::make_pair(std::string("P"), double(15.0)),
  std::make_pair(std::string("S"), double(16.0)),
  std::make_pair(std::string("Cl"), double(17.0)),
  std::make_pair(std::string("Ar"), double(18.0)),
  std::make_pair(std::string("K"), double(19.0)),
  std::make_pair(std::string("Ca"), double(20.0)),
  std::make_pair(std::string("Sc"), double(21.0)),
  std::make_pair(std::string("Ti"), double(22.0)),
  std::make_pair(std::string("V"), double(23.0)),
  std::make_pair(std::string("Cr"), double(24.0)),
  std::make_pair(std::string("Mn"), double(25.0)),
  std::make_pair(std::string("Fe"), double(26.0)),
  std::make_pair(std::string("Co"), double(27.0)),
  std::make_pair(std::string("Ni"), double(28.0)),
  std::make_pair(std::string("Cu"), double(29.0)),
  std::make_pair(std::string("Zn"), double(30.0)),
  std::make_pair(std::string("Ga"), double(31.0)),
  std::make_pair(std::string("Ge"), double(32.0)),
  std::make_pair(std::string("As"), double(33.0)),
  std::make_pair(std::string("Se"), double(34.0)),
  std::make_pair(std::string("Br"), double(35.0)),
  std::make_pair(std::string("Kr"), double(36.0)),
  std::make_pair(std::string("Rb"), double(37.0)),
  std::make_pair(std::string("Sr"), double(38.0)),
  std::make_pair(std::string("Y"), double(39.0)),
  std::make_pair(std::string("Zr"), double(40.0)),
  std::make_pair(std::string("Nb"), double(41.0)),
  std::make_pair(std::string("Mo"), double(42.0)),
  std::make_pair(std::string("Tc"), double(43.0)),
  std::make_pair(std::string("Ru"), double(44.0)),
  std::make_pair(std::string("Rh"), double(45.0)),
  std::make_pair(std::string("Pd"), double(46.0)),
  std::make_pair(std::string("Ag"), double(47.0)),
  std::make_pair(std::string("Cd"), double(48.0)),
  std::make_pair(std::string("In"), double(49.0)),
  std::make_pair(std::string("Sn"), double(50.0)),
  std::make_pair(std::string("Sb"), double(51.0)),
  std::make_pair(std::string("Te"), double(52.0)),
  std::make_pair(std::string("I"), double(53.0)),
  std::make_pair(std::string("Xe"), double(54.0)),
  std::make_pair(std::string("Cs"), double(55.0)),
  std::make_pair(std::string("Ba"), double(56.0)),
  std::make_pair(std::string("La"), double(57.0)),
  std::make_pair(std::string("Ce"), double(58.0)),
  std::make_pair(std::string("Pr"), double(59.0)),
  std::make_pair(std::string("Nd"), double(60.0)),
  std::make_pair(std::string("Pm"), double(61.0)),
  std::make_pair(std::string("Sm"), double(62.0)),
  std::make_pair(std::string("Eu"), double(63.0)),
  std::make_pair(std::string("Gd"), double(64.0)),
  std::make_pair(std::string("Tb"), double(65.0)),
  std::make_pair(std::string("Dy"), double(66.0)),
  std::make_pair(std::string("Ho"), double(67.0)),
  std::make_pair(std::string("Er"), double(68.0)),
  std::make_pair(std::string("Tm"), double(69.0)),
  std::make_pair(std::string("Yb"), double(70.0)),
  std::make_pair(std::string("Lu"), double(71.0)),
  std::make_pair(std::string("Hf"), double(72.0)),
  std::make_pair(std::string("Ta"), double(73.0)),
  std::make_pair(std::string("W"), double(74.0)),
  std::make_pair(std::string("Re"), double(75.0)),
  std::make_pair(std::string("Os"), double(76.0)),
  std::make_pair(std::string("Ir"), double(77.0)),
  std::make_pair(std::string("Pt"), double(78.0)),
  std::make_pair(std::string("Au"), double(79.0)),
  std::make_pair(std::string("Hg"), double(80.0)),
  std::make_pair(std::string("Tl"), double(81.0)),
  std::make_pair(std::string("Pb"), double(82.0)),
  std::make_pair(std::string("Bi"), double(83.0)),
  std::make_pair(std::string("Po"), double(84.0)),
  std::make_pair(std::string("At"), double(85.0)),
  std::make_pair(std::string("Rn"), double(86.0)),
  std::make_pair(std::string("Fr"), double(87.0)),
  std::make_pair(std::string("Ra"), double(88.0)),
  std::make_pair(std::string("Ac"), double(89.0)),
  std::make_pair(std::string("Th"), double(90.0)),
  std::make_pair(std::string("Pa"), double(91.0)),
  std::make_pair(std::string("U"), double(92.0)),
  std::make_pair(std::string("Np"), double(93.0)),
  std::make_pair(std::string("Pu"), double(94.0)),
  std::make_pair(std::string("Am"), double(95.0)),
  std::make_pair(std::string("Cm"), double(96.0)),
  std::make_pair(std::string("Bk"), double(97.0)),
  std::make_pair(std::string("Cf"), double(98.0)),
  std::make_pair(std::string("Es"), double(99.0)),
  std::make_pair(std::string("Fm"), double(100.0)),
  std::make_pair(std::string("Md"), double(101.0)),
  std::make_pair(std::string("No"), double(102.0)),
  std::make_pair(std::string("Lr"), double(103.0)),
  std::make_pair(std::string("Rf"), double(104.0)),
  std::make_pair(std::string("Db"), double(105.0)),
  std::make_pair(std::string("Sg"), double(106.0)),
  std::make_pair(std::string("Bh"), double(107.0)),
  std::make_pair(std::string("Hs"), double(108.0)),
  std::make_pair(std::string("Mt"), double(109.0)),
  std::make_pair(std::string("Ds"), double(110.0)),
  std::make_pair(std::string("Rg"), double(111.0)),
  std::make_pair(std::string("Cn"), double(112.0)),
  std::make_pair(std::string("Nh"), double(113.0)),
  std::make_pair(std::string("Fl"), double(114.0)),
  std::make_pair(std::string("Mc"), double(115.0)),
  std::make_pair(std::string("Lv"), double(116.0)),
  std::make_pair(std::string("Ts"), double(117.0)),
  std::make_pair(std::string("Og"), double(118.0)),
};

} // end namespace detail

/**
 * @brief Converts an element symbol to its corresponding atomic number.
 *
 * @param element The element symbol to be converted.
 * @return The atomic number of the element.
 */
double element_to_z(const std::string & element) {

    // make sure the element is a single character or a two-character element symbol
    if ( element.size() != 1 && element.size() != 2 ) {
        std::cerr << "element_to_z: element given was \"" << element << "\"." << std::endl;
        std::cerr << "              The element should have been a one- or two-character element symbol." << std::endl;
        throw std::runtime_error("element_to_z: element must be a one- or two-character element symbol");
    }

    // get the element symbol in the correct case
    std::string e(element);
    e.at(0) = std::toupper(e.at(0));
    if ( e.size() == 2 ) {
        e.at(1) = std::tolower(e.at(1));
    }

    // look up the element in the map
    auto it = sgchol::detail::element_to_z_map.find(e);

    // check that the element is in the map
    if ( it == sgchol::detail::element_to_z_map.end() ) {
        std::cerr << "element_to_z: element " << e << " was not recognized" << std::endl;
        throw std::runtime_error("element_to_z: element not recognized");
    }

    // return the atomic number
    return it->second;

}

bool element_exists(const std::string & element) {
    if ( element.size() != 1 && element.size() != 2 ) {
        return false;
    }
    std::string e(element);
    e.at(0) = std::toupper(e.at(0));
    if ( e.size() == 2 ) {
        e.at(1) = std::tolower(e.at(1));
    }
    return sgchol::detail::element_to_z_map.find(e) != sgchol::detail::element_to_z_map.end();
}

void pyscf_xyz_to_elems_and_positions(const std::string & xyz, std::vector<std::string> & elems, std::vector<double> & positions) {

    // turn semicolons into whitespace
    std::string xyz_no_semicolons = xyz;
    for ( size_t i = 0; i < xyz_no_semicolons.size(); i++ ) {
        if ( xyz_no_semicolons[i] == ';' ) {
            xyz_no_semicolons[i] = ' ';
        }
    }

    // break up the string into words
    std::stringstream ss(xyz_no_semicolons);
    std::vector<std::string> words;
    std::string word;
    while ( ss >> std::ws >> word ) {
        words.push_back(word);
    }

    // check that the number of words is a multiple of 4
    if ( words.size() % 4 != 0 ) {
        std::cerr << "The number of words in the xyz string is not a multiple of 4." << std::endl;
        throw std::runtime_error("Invalid xyz string");
    }

    elems.resize(words.size() / 4);
    positions.resize( 3 * words.size() / 4 );
    for ( size_t i = 0; i < words.size(); i += 4 ) {
        if ( ! sgchol::element_exists(words.at(i)) ) {
            std::cerr << "Unrecognized element \"" << words.at(i) << "\" in pyscf_xyz_to_elems_and_positions." << std::endl;
            throw std::runtime_error("Invalid xyz string");
        }
        elems.at(i / 4) = words.at(i);
        double x, y, z;
        try {
            x = std::stod(words.at(i + 1));
            y = std::stod(words.at(i + 2));
            z = std::stod(words.at(i + 3));
        } catch ( const std::exception & e ) {
            std::cerr << "Failed to convert a coordinate to a double in pyscf_xyz_to_elems_and_positions." << std::endl;
            throw std::runtime_error("Invalid xyz string");
        }
        positions.at(3 * i / 4 + 0) = x;
        positions.at(3 * i / 4 + 1) = y;
        positions.at(3 * i / 4 + 2) = z;
    }

}

/**
 * @brief Prepares a libint-style xyz file string from a pyscf style xyz string.
 * 
 * @param xyz The xyz string in the pyscf format.
 * @return The xyz string in the libint format.
 * @throws std::runtime_error if the xyz string is malformed.
 */
std::string pyscf_xyz_to_xyz_file_str(const std::string & xyz) {

    // get the elements and their positions
    std::vector<std::string> elems;
    std::vector<double> positions;
    sgchol::pyscf_xyz_to_elems_and_positions(xyz, elems, positions);

    // prepare the xyz file format
    std::stringstream xyz_file_ss;
    xyz_file_ss << elems.size() << std::endl;
    xyz_file_ss << "comment line" << std::endl;
    for ( size_t i = 0; i < elems.size(); i++ ) {
        xyz_file_ss << std::setw(4) << elems.at(i);
        xyz_file_ss << " " << std::setw(30) << std::setprecision(15) << std::scientific << positions.at(3 * i + 0);
        xyz_file_ss << " " << std::setw(30) << std::setprecision(15) << std::scientific << positions.at(3 * i + 1);
        xyz_file_ss << " " << std::setw(30) << std::setprecision(15) << std::scientific << positions.at(3 * i + 2);
        xyz_file_ss << std::endl;
    }

    // return the resulting string
    return xyz_file_ss.str();

}

/**
 * @brief Prepares a pyscf-style string from a libint-style xyz file string.
 * 
 * @param xyz The xyz string in the xyz file format
 * @return The xyz string in the pyscf format.
 * @throws std::runtime_error if the xyz file string is malformed.
 */
std::string xyz_file_str_to_pyscf_xyz(const std::string & xyz) {

    // put the xyz file string into a string stream
    std::stringstream ss(xyz);

    // read the first two lines
    std::string s;
    std::getline(ss, s);
    std::getline(ss, s);

    // read words from the remaining lines
    std::vector<std::string> words;
    while ( ss >> std::ws >> s ) {
        words.push_back(s);
    }

    // ensure the number of words is a multiple of 4
    if ( words.size() % 4 != 0 ) {
        std::cerr << "error in xyz_file_str_to_pyscf_xyz: # of words is not a multiple of 4." << std::endl;
        throw std::runtime_error("Invalid xyz file string");
    }

    // prepare the pyscf xyz string inside a string stream
    std::stringstream pyscf_xyz_ss;
    for (size_t i = 0; i < words.size(); i += 4) {
        if ( i > 0 )
            pyscf_xyz_ss << " ";
        pyscf_xyz_ss << words.at(i + 0) << " "
                     << words.at(i + 1) << " "
                     << words.at(i + 2) << " "
                     << words.at(i + 3) << ";";
    }

    // return the pyscf-format xyz string
    return pyscf_xyz_ss.str();

}

} // end namespace sgchol
