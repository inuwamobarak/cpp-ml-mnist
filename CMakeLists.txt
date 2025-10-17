cmake_minimum_required(VERSION 3.10)
project(cpp_ml_mnist LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(${PROJECT_SOURCE_DIR}/include)

add_executable(mnist_classifier
    src/main.cpp
    src/dataset.cpp
    src/neural_network.cpp
    src/utils.cpp
)