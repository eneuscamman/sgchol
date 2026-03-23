#ifndef SGCHOLESKY_ELEMENT_HANDLING_HPP
#define SGCHOLESKY_ELEMENT_HANDLING_HPP

#include <string>
#include <vector>

namespace sgchol {

double element_to_z(const std::string & element);

bool element_exists(const std::string & element);

std::string pyscf_xyz_to_xyz_file_str(const std::string & xyz);
std::string xyz_file_str_to_pyscf_xyz(const std::string & xyz);

void pyscf_xyz_to_elems_and_positions(const std::string & xyz, std::vector<std::string> & elems, std::vector<double> & positions);

std::vector<std::vector<std::pair<size_t,size_t> > > get_ao_tile_groups(const std::string & xyz, const std::string & basis);

std::vector<std::pair<size_t,size_t> > get_ao_to_tile_group_map(const size_t nao, const std::vector<std::vector<std::pair<size_t,size_t> > > & tile_groups);

std::vector<std::vector<size_t> > get_tile_index_to_ao_map(const size_t nao, const std::vector<std::vector<std::pair<size_t,size_t> > > & tile_groups);

} // end namespace sgchol

#endif