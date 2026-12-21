cmake_minimum_required(VERSION 3.18)
# raisim 2's headers need C++20, which the system g++ 9 cannot compile
find_program(GXX10 g++-10)
if(GXX10 AND NOT CMAKE_CXX_COMPILER AND NOT CMAKE_TOOLCHAIN_FILE MATCHES "Emscripten")
    set(CMAKE_CXX_COMPILER ${GXX10})
endif()
project(raiway_demo_raisim2 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(RAISIM2LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../raisim2Lib" CACHE PATH "raisim2Lib checkout: its raisim SDK and examples/include")
# the training environment's config parser, compiled with every target that builds the environment
set(TRAINING_YAML "${CMAKE_CURRENT_SOURCE_DIR}/src/training/Yaml.cpp")

# under emcmake the build is the browser page instead, against the RaiSim WebAssembly SDK
if(EMSCRIPTEN)
    set(RAISIM_WASM_SDK "${RAISIM2LIB_DIR}/wasm/sdk" CACHE PATH "The unpacked webassembly-sdk-<version> of a raisim2Lib release")
    set(RAIWAY_WEB_URL "" CACHE STRING "Address the page is published at, for the card a shared link shows")
    find_package(rayrai CONFIG REQUIRED PATHS "${RAISIM_WASM_SDK}" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
    add_executable(raiway src/raiway_web.cpp ${TRAINING_YAML})
    target_include_directories(raiway PRIVATE src)
    set_target_properties(raiway PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/site")
    rayrai_add_web_app(raiway TITLE "Raiway trail racing on RaiSim"
        DESCRIPTION "A wheel-legged robot races autonomously to the final zone of seventeen parkour tracks with one RL policy, simulated by RaiSim in your browser."
        URL "${RAIWAY_WEB_URL}"
        ASSETS "${CMAKE_CURRENT_SOURCE_DIR}/rsc/raiway@/assets/raiway")
    target_compile_definitions(raiway PRIVATE RAIWAY_RSC="/assets/raiway")
    target_compile_options(raiway PRIVATE -O3)
    # -O2 at link optimizes the 27 MB module in about 2/3 of -O3's time, for a 1 % larger file
    target_link_options(raiway PRIVATE -O2)
    # GitHub Pages serves index.html at the site's address
    add_custom_target(raiway_index ALL "${CMAKE_COMMAND}" -E copy_if_different raiway.html index.html
        WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/site" VERBATIM)
    add_dependencies(raiway_index raiway)
    return()
endif()

list(APPEND CMAKE_PREFIX_PATH "${RAISIM2LIB_DIR}/raisim")
find_package(raisim CONFIG REQUIRED)

foreach(target raiway_demo raiway_parity raiway_core_test)
    if(target STREQUAL raiway_demo)
        add_executable(${target} src/raiway_demo.cpp ${TRAINING_YAML})
    elseif(target STREQUAL raiway_parity)
        # tools/parity_dump.py's training rollouts, run again by the demo's controller
        add_executable(${target} tools/parity_test.cpp ${TRAINING_YAML})
    else()
        # checks of the patches and episodes that need no training env
        add_executable(${target} tools/core_test.cpp ${TRAINING_YAML})
    endif()
    target_include_directories(${target} PRIVATE src "${RAISIM2LIB_DIR}/examples/include")
    target_link_libraries(${target} PRIVATE raisim::raisim pthread)
    target_compile_options(${target} PRIVATE $<$<CONFIG:Release>:-O3>)
endforeach()
# the training module's flags: its fused multiply-adds decide which grid vertices a primitive's edge covers
target_compile_options(raiway_parity PRIVATE -march=native -mtune=native)
