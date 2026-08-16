cmake_minimum_required(VERSION 3.20)
project(needle_native_bench LANGUAGES CXX)

set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
set(CMAKE_CXX_STANDARD 20)
option(NEEDLE_M4_TUNE "Tune copied Cactus kernels for Apple M4" ON)

set(CACTUS_KERNELS_SOURCE ${CMAKE_CURRENT_BINARY_DIR}/cactus-kernels-source)
file(REMOVE_RECURSE ${CACTUS_KERNELS_SOURCE})
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/cactus/cactus-kernels/
     DESTINATION ${CACTUS_KERNELS_SOURCE})
execute_process(
    COMMAND /usr/bin/patch -p1 -i ${CMAKE_CURRENT_SOURCE_DIR}/patches/cactus-m4-spin-gemv.patch
    WORKING_DIRECTORY ${CACTUS_KERNELS_SOURCE}
    RESULT_VARIABLE CACTUS_PATCH_RESULT)
if(NOT CACTUS_PATCH_RESULT EQUAL 0)
    message(FATAL_ERROR "Could not apply the M4 Cactus kernel patch")
endif()
add_subdirectory(${CACTUS_KERNELS_SOURCE} ${CMAKE_CURRENT_BINARY_DIR}/cactus-kernels)

# The shipped library is a generic arm64 build. This backend deliberately
# targets the machine selected for this project: Apple M4 Pro.
if(NEEDLE_M4_TUNE)
    target_compile_options(cactus_kernels PRIVATE -mcpu=apple-m4 -O3)
endif()

add_executable(bench_cq2 bench_cq2.cpp)
if(NEEDLE_M4_TUNE)
    target_compile_options(bench_cq2 PRIVATE -mcpu=apple-m4 -O3)
endif()
target_link_libraries(bench_cq2 PRIVATE cactus_kernels)

add_library(needle_fast SHARED needle_fast.cpp)
target_compile_options(needle_fast PRIVATE -mcpu=apple-m4 -O3 -ffast-math)
target_link_libraries(needle_fast PRIVATE cactus_kernels)
set_target_properties(needle_fast PROPERTIES OUTPUT_NAME needle_fast)
