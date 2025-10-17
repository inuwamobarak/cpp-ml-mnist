#include "dataset.h"
#include "neural_network.h"
#include <iostream>
#include <vector>

int main() {
    std::string train_images = "data/train-images-idx3-ubyte";
    std::string train_labels = "data/train-labels-idx1-ubyte";
    std::string test_images  = "data/t10k-images-idx3-ubyte";
    std::string test_labels  = "data/t10k-labels-idx1-ubyte";

    int n_train, rows, cols;
    auto X_train = load_mnist_images(train_images, n_train, rows, cols);
    int n_train_labels;
    auto y_train = load_mnist_labels(train_labels, n_train_labels);

    int n_test;
    auto X_test = load_mnist_images(test_images, n_test, rows, cols);
    int n_test_labels;
    auto y_test = load_mnist_labels(test_labels, n_test_labels);

    if (X_train.empty() || y_train.empty() || X_test.empty() || y_test.empty()) {
        std::cerr << "Ensure MNIST files are in data/ and readable.\n";
        return 1;
    }

    std::cout << "Train images: " << n_train << "  Test images: " << n_test << "  Image size: " << rows << "x" << cols << "\n";

    // configure network
    std::vector<int> sizes = {rows*cols, 64, 10};
    NeuralNetwork nn(sizes);

    // quick run settings (tweak as desired)
    int epochs = 5;
    int batch_size = 64;
    double lr = 0.1;

    // train (using test set as validation for simplicity)
    nn.train(X_train, y_train, epochs, batch_size, lr, X_test, y_test);

    // final evaluation on test set
    int correct = 0;
    for (int i = 0; i < n_test; ++i) {
        auto p = nn.predict(X_test[i]);
        int pred = std::distance(p.begin(), std::max_element(p.begin(), p.end()));
        if (pred == y_test[i]) ++correct;
    }
    std::cout << "Test accuracy: " << (100.0 * correct / n_test) << "%\n";

    nn.save_weights("models/weights.txt");
    std::cout << "Weights saved to models/weights.txt\n";
    return 0;
}