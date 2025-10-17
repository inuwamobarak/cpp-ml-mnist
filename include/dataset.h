#pragma once
#include <string>
#include <vector>

std::vector<std::vector<double>> load_mnist_images(const std::string& path, int& num_images, int& rows, int& cols);
std::vector<int> load_mnist_labels(const std::string& path, int& num_labels);