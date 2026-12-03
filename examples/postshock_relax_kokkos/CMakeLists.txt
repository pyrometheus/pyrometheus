cmake_minimum_required(VERSION 3.18)
project(postshock_relax_kokkos LANGUAGES CXX)

# Kokkos 5 needs C++20.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Kokkos REQUIRED)

# The directory with air5.hpp and air5_extras.hpp, written by generate.py.
set(PYRO_GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated" CACHE PATH
    "Directory with the headers that generate.py writes")
# The directory with pyrometheus_kokkos.hpp: the output of
#   python -c "from pyrometheus.codegen.cpp_bandit import kokkos_include_directory as d; print(d())"
set(PYRO_KOKKOS_INCLUDE_DIR "" CACHE PATH
    "Directory with pyrometheus_kokkos.hpp")

add_executable(postshock postshock.cpp)
target_include_directories(postshock PRIVATE
    ${PYRO_GENERATED_DIR} ${PYRO_KOKKOS_INCLUDE_DIR})
target_link_libraries(postshock Kokkos::kokkos)
