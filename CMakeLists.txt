cmake_minimum_required(VERSION 3.16)
project(chroma_dsp_headers VERSION 1.0.0 LANGUAGES CXX)

add_library(chroma_dsp INTERFACE)
add_library(chroma_dsp::chroma_dsp ALIAS chroma_dsp)

target_include_directories(chroma_dsp INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(chroma_dsp INTERFACE cxx_std_17)

option(CHROMA_DSP_BUILD_TESTS "Build chroma-dsp-headers unit tests" ON)

if(CHROMA_DSP_BUILD_TESTS)
    enable_testing()

    add_executable(test_dsp_headers tests/test_dsp_headers.cpp)
    target_link_libraries(test_dsp_headers PRIVATE chroma_dsp::chroma_dsp)
    set_target_properties(test_dsp_headers PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    if(MSVC)
        target_compile_options(test_dsp_headers PRIVATE /W4 /WX /permissive-)
    else()
        target_compile_options(test_dsp_headers PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()

    add_test(NAME test_dsp_headers COMMAND test_dsp_headers)
endif()
