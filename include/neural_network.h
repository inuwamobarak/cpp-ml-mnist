#pragma once
#include <vector>
#include <random>
#include <string>

class NeuralNetwork {
public:
    NeuralNetwork(const std::vector<int>& sizes);
    std::vector<double> predict(const std::vector<double>& input);
    void train(const std::vector<std::vector<double>>& X, const std::vector<int>& y,
               int epochs, int batch_size, double learning_rate, const std::vector<std::vector<double>>& X_val = {}, const std::vector<int>& y_val = {});
    void save_weights(const std::string& path) const;
    void load_weights(const std::string& path);

private:
    std::vector<int> sizes_;
    int L_;
    std::vector<std::vector<std::vector<double>>> weights_; // [layer][neuron][prev_neuron]
    std::vector<std::vector<double>> biases_; // [layer][neuron]

    // activations and intermediates used in forward/backward
    std::vector<std::vector<double>> activations_;
    std::vector<std::vector<double>> zs_;

    void forward(const std::vector<double>& x);
    void backward(const std::vector<double>& y_true,
                  std::vector<std::vector<std::vector<double>>>& nabla_w,
                  std::vector<std::vector<double>>& nabla_b);
};