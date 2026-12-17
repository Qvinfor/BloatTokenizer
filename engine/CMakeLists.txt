cmake_minimum_required(VERSION 3.16)
project(curriculum_tokenizer VERSION 0.4.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(pybind11 REQUIRED)
find_package(Threads REQUIRED)

add_library(tokenizer_lib STATIC src/tokenizer.cpp)
target_include_directories(tokenizer_lib PUBLIC include)
target_link_libraries(tokenizer_lib PUBLIC Threads::Threads)

pybind11_add_module(_cpp_tokenizer src/bindings.cpp src/tokenizer.cpp)
target_include_directories(_cpp_tokenizer PUBLIC include)
target_link_libraries(_cpp_tokenizer PRIVATE Threads::Threads)

if(MSVC)
    target_compile_options(tokenizer_lib PRIVATE /W4 $<$<NOT:$<CONFIG:Debug>>:/O2>)
    target_compile_options(_cpp_tokenizer PRIVATE /W4 $<$<NOT:$<CONFIG:Debug>>:/O2>)
else()
    target_compile_options(tokenizer_lib PRIVATE -Wall -Wextra -Wpedantic $<$<NOT:$<CONFIG:Debug>>:-O3>)
    target_compile_options(_cpp_tokenizer PRIVATE -Wall -Wextra -Wpedantic $<$<NOT:$<CONFIG:Debug>>:-O3>)
endif()
