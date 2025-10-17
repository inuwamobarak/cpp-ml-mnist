# 🧠 MNIST Digit Classifier in C++

A simple neural network built **from scratch** in C++ to classify handwritten digits (0–9) using the MNIST dataset.

## Features
- Implemented using only STL (no external ML libraries)
- Forward/backward propagation (one hidden layer)
- Mini-batch SGD
- Configurable hyperparameters
- Loads MNIST binary files from `data/`

## File structure
```
cpp-ml-mnist/
├── CMakeLists.txt
├── README.md
├── data/                # Download MNIST files here
├── include/
│   ├── dataset.h
│   ├── neural_network.h
│   └── utils.h
├── src/
│   ├── main.cpp
│   ├── dataset.cpp
│   ├── neural_network.cpp
│   └── utils.cpp
└── models/
    └── weights.txt
```

## Build & Run
1. Download MNIST files (binary) into `data/`:
   - `train-images-idx3-ubyte`
   - `train-labels-idx1-ubyte`
   - `t10k-images-idx3-ubyte`
   - `t10k-labels-idx1-ubyte`
   from http://yann.lecun.com/exdb/mnist/

2. Build:
```bash
mkdir build && cd build
cmake ..
make -j
```

3. Run (defaults: small quick training):
```bash
./mnist_classifier
```

You can edit hyperparameters in `main.cpp`.