#include <cstdlib>
#include <iostream>
#include <exception>
#include <stdexcept>
#include <stdio.h>
#include "python_stuff.hpp"

std::string sgchol::script_finding::find_script_in_install_or_build(const std::string& script_name) {

  // get the two paths at which the script might be found
  const std::string install_path(sgchol::script_finding::script_install_dir() + "/" + script_name);
  const std::string   build_path(sgchol::script_finding::script_build_dir()   + "/" + script_name);

  // first check if the script is found at the intall location
  if (install_path.size() > 0) {
    
    const int ret = std::system(("ls " + install_path + " > /dev/null 2> /dev/null").c_str());
    const int ec = WEXITSTATUS(ret);

    // if the script was found at the install location, return that path
    if ( ec == 0 ) {
      return install_path;
    }

  }

  // next check if the script is found at the build location
  const int ret = std::system(("ls " + build_path + " > /dev/null 2> /dev/null").c_str());
  const int ec = WEXITSTATUS(ret);

  // if the script was not found, that's an error
  if ( ec != 0 ) {
    std::cerr << "failed to locate the python script " << script_name << std::endl;
    throw std::runtime_error("failed to locate the python script " + script_name);
  }

  // return the path to the build location
  return build_path;

}

std::string sgchol::script_for_make_scratch_dir() {
  return sgchol::script_finding::find_script_in_install_or_build("prepare_scratch_dir.py");
}

std::string sgchol::script_for_rm_scratch_dir() {
  return sgchol::script_finding::find_script_in_install_or_build("delete_scratch_dir.py");
}

std::string sgchol::script_for_rm_scratch_files() {
  return sgchol::script_finding::find_script_in_install_or_build("delete_scratch_files.py");
}