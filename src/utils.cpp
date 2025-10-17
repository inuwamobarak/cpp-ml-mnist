#include "utils.h"
#include <random>
#include <cmath>
#include <algorithm>

double rand_double() {
    static std::mt19937 rng(42);
    static std::uniform_real_distribution<double> dist(-1.0, 1.0);
    return dist(rng);
}

std::vector<double> softmax(const std::vector<double>& z) {
    std::vector<double> out(z.size());
    double maxv = *std::max_element(z.begin(), z.end());
    double sum = 0.0;
    for (size_t i = 0; i < z.size(); ++i) {
        out[i] = std::exp(z[i] - maxv);
        sum += out[i];
    }
    for (size_t i = 0; i < z.size(); ++i) out[i] /= sum;
    return out;
}

double cross_entropy_loss(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
    double eps = 1e-12;
    double loss = 0.0;
    for (size_t i = 0; i < y_true.size(); ++i) {
        loss -= y_true[i] * std::log(y_pred[i] + eps);
    }
    return loss;
}