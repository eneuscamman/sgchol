#include <vector>
#include <algorithm>
#include <utility>
#include <stdexcept>
#include <exception>
#include <iostream>
#include <iomanip>
#include <string>
#include <cctype>
#include <cmath>
#include "element_handling.hpp"

namespace sgchol {

/**
 * @brief Returns the tile groups for atomic orbitals (AOs) based on the given XYZ coordinates and basis.
 *
 *   Each tile group is specified by a vector of pairs of size_t, where each pair represents
 *   the start and stop indices of a range of AOs that is part of the tile group.
 *
 * @param xyz The pyscf-style XYZ coordinates of the molecule.
 * @param basis The basis type for the AOs.
 * @return The tile groups for AOs, represented as a vector of vectors of pairs of size_t.
 *
 * @throws std::runtime_error if an unsupported element or basis is encountered, or if some atoms are not assigned a number of AOs.
 */
std::vector<std::vector<std::pair<size_t,size_t> > > get_ao_tile_groups(const std::string & xyz, const std::string & basis) {

    // get the elements and positions
    std::vector<std::string> elems;
    std::vector<double> positions;
    sgchol::pyscf_xyz_to_elems_and_positions(xyz, elems, positions);

    // get the atomic numbers
    std::vector<double> atomic_numbers(elems.size());
    for (size_t i = 0; i < elems.size(); i++) {
        atomic_numbers.at(i) = sgchol::element_to_z(elems.at(i));
    }

    // count the number of "heavy" atoms (i.e. non-hydrogen atoms)
    const size_t nheavy = std::count_if(atomic_numbers.begin(), atomic_numbers.end(), [](double z) { return z > 1.5; });

    // set the minimum atomic number to anchor a tile group
    const double min_to_anchor = ( nheavy > 0 ? 1.5 : 0.5 );

    const size_t flag = elems.size() + 10;

    std::vector<size_t> elem_to_group_map(elems.size(), flag);
    std::vector<std::vector<std::pair<size_t,size_t> > > retval;

    std::string basis_lower(basis);
    std::transform(basis_lower.begin(), basis_lower.end(), basis_lower.begin(), [](char c) { return char(std::tolower(c)); });

    // get number of AOs on each atom
    std::vector<size_t> nao_per_atom(elems.size(), 0);
    if ( basis_lower == "cc-pvdz") {

        // get number of AOs on each atom
        for (size_t i = 0; i < elems.size(); i++) {
            if (atomic_numbers.at(i) < 2.5 ) { // H and He
                nao_per_atom.at(i) = 2 + 3; // s + p
            } else if (atomic_numbers.at(i) > 2.5 && atomic_numbers.at(i) < 10.5) { // Li to Ne
                nao_per_atom.at(i) = 3 + 6 + 5; // s + p + d
            } else if (atomic_numbers.at(i) > 10.5 && atomic_numbers.at(i) < 18.5) { // Na to Ar
                nao_per_atom.at(i) = 4 + 9 + 5; // s + p + d
            } else {
                std::cerr << "error in get_ao_tile_groups: element \"" << elems.at(i) << "\" not currently supported for this basis." << std::endl;
                throw std::runtime_error("error in get_ao_tile_groups: element not currently supported for this basis.");
            }
        }

    } else if ( basis_lower == "aug-cc-pvdz") {

        // print a warning, because we are lumping all of an atoms' AOs into one tile group, which is not ideal for augmented basis sets
        std::cout << "\nWARNING: sgchol tile grouping is not yet set up to handle augmented basis sets well.  Performance may be poor.\n" << std::endl;

        // get number of AOs on each atom
        for (size_t i = 0; i < elems.size(); i++) {
            if (atomic_numbers.at(i) < 2.5 ) { // H and He
                nao_per_atom.at(i) = 2 + 3 + 1 + 3; // s + p + aug-s + aug-p
            } else if (atomic_numbers.at(i) > 2.5 && atomic_numbers.at(i) < 10.5) { // Li to Ne
                nao_per_atom.at(i) = 3 + 6 + 5 + 1 + 3 + 5; // s + p + d + aug-s + aug-p + aug-d
            } else if (atomic_numbers.at(i) > 10.5 && atomic_numbers.at(i) < 18.5) { // Na to Ar
                nao_per_atom.at(i) = 4 + 9 + 5 + 1 + 3 + 5; // s + p + d + aug-s + aug-p + aug-d
            } else {
                std::cerr << "error in get_ao_tile_groups: element \"" << elems.at(i) << "\" not currently supported for this basis." << std::endl;
                throw std::runtime_error("error in get_ao_tile_groups: element not currently supported for this basis.");
            }
        }

    } else if ( basis_lower == "6-31g") {

        // get number of AOs on each atom
        for (size_t i = 0; i < elems.size(); i++) {
            if (atomic_numbers.at(i) < 2.5 ) { // H and He
                nao_per_atom.at(i) = 2; // s
            } else if (atomic_numbers.at(i) > 2.5 && atomic_numbers.at(i) < 10.5) { // Li to Ne
                nao_per_atom.at(i) = 3 + 6; // s + p
            } else if (atomic_numbers.at(i) > 10.5 && atomic_numbers.at(i) < 18.5) { // Na to Ar
                nao_per_atom.at(i) = 4 + 9; // s + p
            } else {
                std::cerr << "error in get_ao_tile_groups: element \"" << elems.at(i) << "\" not currently supported for this basis." << std::endl;
                throw std::runtime_error("error in get_ao_tile_groups: element not currently supported for this basis.");
            }
        }

    } else {
        std::cerr << "error in get_ao_tile_groups: basis \"" << basis << "\" not supported." << std::endl;
        throw std::runtime_error("error in get_ao_tile_groups: basis \"" + basis + "\" not supported.");
    }
    
    // check that all atoms were assigned a number of AOs
    if (std::any_of(nao_per_atom.begin(), nao_per_atom.end(), [](size_t x) { return x == 0; })) {
        std::cerr << "error in get_ao_tile_groups: some atoms were not assigned a number of AOs." << std::endl;
        throw std::runtime_error("error in get_ao_tile_groups: some atoms were not assigned a number of AOs.");
    }

    // create tile groups for each anchoring atom
    for (size_t i = 0, j = 0, ao_start = 0; i < elems.size(); i++) {
        if (atomic_numbers.at(i) > min_to_anchor && atomic_numbers.at(i) < 10.5) {
            retval.push_back( std::vector<std::pair<size_t,size_t> >{std::make_pair(ao_start, ao_start + nao_per_atom.at(i))} );
            elem_to_group_map.at(i) = j;
            j++;
        } else if (atomic_numbers.at(i) > 10.5) {
            std::cerr << "error in get_ao_tile_groups: element \"" << elems.at(i) << "\" not currently supported for this basis." << std::endl;
            throw std::runtime_error("error in get_ao_tile_groups: element not currently supported for this basis.");
        }
        ao_start += nao_per_atom.at(i);
    }

    // if possible, group H atoms together with the nearest heavy atom
    for (size_t i = 0, ao_start = 0; i < elems.size() && nheavy > 0; i++) {
        if (atomic_numbers.at(i) < min_to_anchor) {
            double best_distance = -1.0;
            size_t best_group = flag;
            for (size_t j = 0; j < elems.size(); j++) {
                if (atomic_numbers.at(j) > min_to_anchor) {
                    const double dist = std::sqrt(    std::pow(positions.at(3*i+0) - positions.at(3*j+0), 2)
                                                    + std::pow(positions.at(3*i+1) - positions.at(3*j+1), 2)
                                                    + std::pow(positions.at(3*i+2) - positions.at(3*j+2), 2) );
                    if (best_distance < 0.0 || dist < best_distance) {
                        best_distance = dist;
                        best_group = elem_to_group_map.at(j);
                    }
                }
            }
            if ( best_distance < 0.0 ) {
                std::cerr << "error in get_ao_tile_groups: no heavy atoms found for H atom." << std::endl;
                throw std::runtime_error("error in get_ao_tile_groups: no heavy atoms found for H atom.");
            }
            retval.at(best_group).push_back( std::make_pair(ao_start, ao_start + nao_per_atom.at(i)) );
            elem_to_group_map.at(i) = best_group;
        }
        ao_start += nao_per_atom[i];
    }

    if (std::any_of(elem_to_group_map.begin(), elem_to_group_map.end(), [=](size_t x) { return x == flag; })) {
        std::cerr << "error in get_ao_tile_groups: some atoms were not assigned to a tile group." << std::endl;
        throw std::runtime_error("error in get_ao_tile_groups: some atoms were not assigned to a tile group.");
    }

    return retval;

}

/**
 * @brief Returns a mapping from atomic orbitals (AOs) to tile groups.
 *
 * The mapping is in the form of a vector of pairs of size_t.
 * The ith element tells the info for the ith AO.
 * The element's first member is the index of the tile group,
 * and the second member is the index of the AO within the tile group.
 *
 * @param nao The number of atomic orbitals.
 * @param tile_groups A vector of vectors of pairs representing the tile groups. See sgchol::get_ao_tile_groups.
 *
 * @return A vector of pairs representing the mapping of AOs to tile groups.
 */
std::vector<std::pair<size_t,size_t> > get_ao_to_tile_group_map(const size_t nao, const std::vector<std::vector<std::pair<size_t,size_t> > > & tile_groups) {
    const std::pair<size_t,size_t> flag(tile_groups.size() + 10, size_t(0));
    std::vector<std::pair<size_t,size_t> > retval(nao, flag);
    for (size_t i = 0; i < tile_groups.size(); i++) {
        size_t offset = 0;
        for (auto p : tile_groups.at(i)) {
            for (size_t j = p.first; j < p.second; j++) {
                if (retval.at(j) != flag) {
                    std::cerr << "error in get_ao_to_tile_group_map: AO " << j << " was assigned to multiple tile groups." << std::endl;
                    throw std::runtime_error("error in get_ao_to_tile_group_map: AO was assigned to multiple tile groups.");
                }
                retval.at(j) = std::make_pair(i, offset + j - p.first);
            }
            offset += p.second - p.first;
        }
    }
    if (std::any_of(retval.begin(), retval.end(), [=](std::pair<size_t,size_t> p) { return p == flag; })) {
        std::cerr << "error in get_ao_to_tile_group_map: some AOs were not assigned to a tile group." << std::endl;
        throw std::runtime_error("error in get_ao_to_tile_group_map: some AOs were not assigned to a tile group.");
    }
    return retval;
}

/**
 * @brief Returns a mapping from tile indices to overall AO indices.
 *
 * The mapping is in the form of a vector of vectors of size_t.
 * There is one vector for each tile group.
 * The elements of each vector are the AO indices corresponding to the tile indices.
 * So, if we are working with the ith tile and have an index j within that tile,
 * then the AO index is given by retval[i][j].
 *
 * @param nao The number of atomic orbitals.
 * @param tile_groups A vector of vectors of pairs representing the tile groups. See sgchol::get_ao_tile_groups.
 *
 * @return A vector of vectors representing the mapping of tile indices to AO indices.
 */
std::vector<std::vector<size_t> > get_tile_index_to_ao_map(const size_t nao, const std::vector<std::vector<std::pair<size_t,size_t> > > & tile_groups) {
    std::vector<std::vector<size_t> > retval(tile_groups.size());
    for (size_t i = 0; i < tile_groups.size(); i++) {
        for (auto p : tile_groups.at(i)) {
            for (size_t j = p.first; j < p.second; j++) {
                retval.at(i).push_back(j);
            }
        }
    }
    return retval;
}

} // end namespace sgchol
