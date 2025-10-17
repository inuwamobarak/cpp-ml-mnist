#pragma once
#include <vector>
#include <string>

double rand_double();
std::vector<double> softmax(const std::vector<double>& z);
double cross_entropy_loss(const std::vector<double>& y_true, const std::vector<double>& y_pred);