#include "neural_network.h"
#include "utils.h"
#include <fstream>
#include <iostream>
#include <cmath>
#include <algorithm>

NeuralNetwork::NeuralNetwork(const std::vector<int>& sizes) : sizes_(sizes), L_(sizes.size()) {
    weights_.resize(L_);
    biases_.resize(L_);
    for (int l = 1; l < L_; ++l) {
        weights_[l].resize(sizes_[l], std::vector<double>(sizes_[l-1]));
        biases_[l].resize(sizes_[l]);
        for (int i = 0; i < sizes_[l]; ++i) {
            biases_[l][i] = rand_double() * 0.1;
            for (int j = 0; j < sizes_[l-1]; ++j)
                weights_[l][i][j] = rand_double() * std::sqrt(2.0 / sizes_[l-1]);
        }
    }
    activations_.resize(L_);
    zs_.resize(L_);
    for (int l = 0; l < L_; ++l) {
        activations_[l].resize(sizes_[l]);
        zs_[l].resize(sizes_[l]);
    }
}

void NeuralNetwork::forward(const std::vector<double>& x) {
    activations_[0] = x;
    for (int l = 1; l < L_; ++l) {
        for (int i = 0; i < sizes_[l]; ++i) {
            double z = biases_[l][i];
            for (int j = 0; j < sizes_[l-1]; ++j)
                z += weights_[l][i][j] * activations_[l-1][j];
            zs_[l][i] = z;
            if (l == L_ - 1) {
                // output layer: keep z, softmax applied later
                activations_[l][i] = z;
            } else {
                // hidden layers: ReLU
                activations_[l][i] = std::max(0.0, z);
            }
        }
    }
}

std::vector<double> NeuralNetwork::predict(const std::vector<double>& input) {
    forward(input);
    return softmax(activations_.back());
}

void NeuralNetwork::backward(const std::vector<double>& y_true,
                  std::vector<std::vector<std::vector<double>>>& nabla_w,
                  std::vector<std::vector<double>>& nabla_b) {
    // compute delta for output layer (softmax + cross-entropy)
    int L = L_ - 1;
    std::vector<double> y_pred = softmax(zs_[L]);
    std::vector<double> delta(sizes_[L]);
    for (int i = 0; i < sizes_[L]; ++i) delta[i] = y_pred[i] - y_true[i];

    // gradients for output layer
    for (int i = 0; i < sizes_[L]; ++i) {
        nabla_b[L][i] += delta[i];
        for (int j = 0; j < sizes_[L-1]; ++j)
            nabla_w[L][i][j] += delta[i] * activations_[L-1][j];
    }

    // backpropagate through hidden layers (ReLU)
    for (int l = L - 1; l >= 1; --l) {
        std::vector<double> sp(sizes_[l]);
        for (int i = 0; i < sizes_[l]; ++i)
            sp[i] = (zs_[l][i] > 0.0) ? 1.0 : 0.0;

        std::vector<double> delta_l(sizes_[l], 0.0);
        for (int i = 0; i < sizes_[l]; ++i) {
            double sum = 0.0;
            for (int k = 0; k < sizes_[l+1]; ++k)
                sum += weights_[l+1][k][i] * delta[k];
            delta_l[i] = sum * sp[i];
        }
        // accumulate gradients
        for (int i = 0; i < sizes_[l]; ++i) {
            nabla_b[l][i] += delta_l[i];
            for (int j = 0; j < sizes_[l-1]; ++j)
                nabla_w[l][i][j] += delta_l[i] * activations_[l-1][j];
        }
        delta.swap(delta_l);
    }
}

void NeuralNetwork::train(const std::vector<std::vector<double>>& X, const std::vector<int>& y,
               int epochs, int batch_size, double learning_rate, const std::vector<std::vector<double>>& X_val, const std::vector<int>& y_val) {
    int n = X.size();
    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;

    for (int ep = 0; ep < epochs; ++ep) {
        // simple shuffle
        std::shuffle(idx.begin(), idx.end(), std::mt19937(42 + ep));
        for (int bstart = 0; bstart < n; bstart += batch_size) {
            int bend = std::min(bstart + batch_size, n);
            // init gradients
            std::vector<std::vector<std::vector<double>>> nabla_w(L_);
            std::vector<std::vector<double>> nabla_b(L_);
            for (int l = 1; l < L_; ++l) {
                nabla_w[l].assign(sizes_[l], std::vector<double>(sizes_[l-1], 0.0));
                nabla_b[l].assign(sizes_[l], 0.0);
            }
            // accumulate over batch
            for (int ii = bstart; ii < bend; ++ii) {
                int i = idx[ii];
                forward(X[i]);
                std::vector<double> y_true(sizes_.back(), 0.0);
                y_true[y[i]] = 1.0;
                backward(y_true, nabla_w, nabla_b);
            }
            // update weights
            double eta = learning_rate / (bend - bstart);
            for (int l = 1; l < L_; ++l) {
                for (int i = 0; i < sizes_[l]; ++i) {
                    biases_[l][i] -= eta * nabla_b[l][i];
                    for (int j = 0; j < sizes_[l-1]; ++j)
                        weights_[l][i][j] -= eta * nabla_w[l][i][j];
                }
            }
        }
        // optional validation
        if (!X_val.empty() && !y_val.empty()) {
            int correct = 0;
            for (size_t i = 0; i < X_val.size(); ++i) {
                auto p = predict(X_val[i]);
                int pred = std::distance(p.begin(), std::max_element(p.begin(), p.end()));
                if (pred == y_val[i]) ++correct;
            }
            std::cout << "Epoch " << (ep+1) << "/" << epochs << " - val acc: " << (100.0 * correct / X_val.size()) << "%\n";
        } else {
            std::cout << "Epoch " << (ep+1) << "/" << epochs << " completed\n";
        }
    }
}

void NeuralNetwork::save_weights(const std::string& path) const {
    std::ofstream ofs(path);
    for (int l = 1; l < L_; ++l) {
        ofs << sizes_[l] << " " << sizes_[l-1] << "\n";
        for (int i = 0; i < sizes_[l]; ++i) {
            ofs << biases_[l][i];
            for (int j = 0; j < sizes_[l-1]; ++j) ofs << " " << weights_[l][i][j];
            ofs << "\n";
        }
    }
}

void NeuralNetwork::load_weights(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return;
    for (int l = 1; l < L_; ++l) {
        int a, b;
        ifs >> a >> b;
        for (int i = 0; i < a; ++i) {
            ifs >> biases_[l][i];
            for (int j = 0; j < b; ++j) ifs >> weights_[l][i][j];
        }
    }
}