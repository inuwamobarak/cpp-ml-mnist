#include "dataset.h"
#include <fstream>
#include <iostream>
#include <vector>
#include <cstdint>

static int swap_endian(int val) {
    unsigned char c1 = val & 255;
    unsigned char c2 = (val >> 8) & 255;
    unsigned char c3 = (val >> 16) & 255;
    unsigned char c4 = (val >> 24) & 255;
    return ((int)c1 << 24) + ((int)c2 << 16) + ((int)c3 << 8) + c4;
}

std::vector<std::vector<double>> load_mnist_images(const std::string& path, int& num_images, int& rows, int& cols) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::cerr << "Could not open " << path << std::endl;
        return {};
    }
    int magic = 0, n_images = 0, n_rows = 0, n_cols = 0;
    file.read(reinterpret_cast<char*>(&magic), 4);
    file.read(reinterpret_cast<char*>(&n_images), 4);
    file.read(reinterpret_cast<char*>(&n_rows), 4);
    file.read(reinterpret_cast<char*>(&n_cols), 4);
    magic = swap_endian(magic);
    n_images = swap_endian(n_images);
    n_rows = swap_endian(n_rows);
    n_cols = swap_endian(n_cols);
    num_images = n_images;
    rows = n_rows;
    cols = n_cols;
    std::vector<std::vector<double>> images(n_images, std::vector<double>(n_rows * n_cols));
    for (int i = 0; i < n_images; ++i) {
        for (int j = 0; j < n_rows * n_cols; ++j) {
            unsigned char px = 0;
            file.read(reinterpret_cast<char*>(&px), 1);
            images[i][j] = px / 255.0;
        }
    }
    return images;
}

std::vector<int> load_mnist_labels(const std::string& path, int& num_labels) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::cerr << "Could not open " << path << std::endl;
        return {};
    }
    int magic = 0, n_labels = 0;
    file.read(reinterpret_cast<char*>(&magic), 4);
    file.read(reinterpret_cast<char*>(&n_labels), 4);
    magic = swap_endian(magic);
    n_labels = swap_endian(n_labels);
    num_labels = n_labels;
    std::vector<int> labels(n_labels);
    for (int i = 0; i < n_labels; ++i) {
        unsigned char lab = 0;
        file.read(reinterpret_cast<char*>(&lab), 1);
        labels[i] = static_cast<int>(lab);
    }
    return labels;
}