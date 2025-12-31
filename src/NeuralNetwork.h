#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H

#include <Arduino.h>
#include <math.h>

// --- AI MODEL CONFIGURATION ---
// These are the "Trained Brain" numbers. 
// YOU MUST REPLACE THESE with your own Python training results later.
// Currently, these are random/dummy weights for demonstration.

// Architecture: 5 Inputs -> Hidden Layer (4 Neurons) -> Output Layer (2 Neurons: Sys, Dia)

const int INPUT_NODES = 5;
const int HIDDEN_NODES = 4;
const int OUTPUT_NODES = 2;

// Weights from Input to Hidden Layer
const float w_hidden[INPUT_NODES][HIDDEN_NODES] = {
    {0.1, -0.2, 0.5, 0.1}, // Weights for PTT
    {0.4, 0.1, -0.1, 0.9}, // Weights for HR
    {-0.5, 0.3, 0.2, 0.2}, // Weights for Amplitude
    {0.2, -0.1, 0.4, 0.1}, // Weights for Rise Time
    {0.1, 0.1, 0.1, 0.1}   // Weights for Decay Time
};

// Biases for Hidden Layer
const float b_hidden[HIDDEN_NODES] = {0.1, -0.1, 0.0, 0.2};

// Weights from Hidden to Output Layer
const float w_output[HIDDEN_NODES][OUTPUT_NODES] = {
    {0.5, 0.2},
    {-0.3, 0.6},
    {0.8, -0.1},
    {0.1, 0.4}
};

// Biases for Output Layer
const float b_output[OUTPUT_NODES] = {110.0, 70.0}; // Base BP values

class BP_NeuralNet {
  public:
    // Activation Function (ReLU - Rectified Linear Unit)
    // Helps the AI understand non-linear data
    float relu(float x) {
        return (x > 0) ? x : 0;
    }

    // The "Think" Function
    void predict(float* inputs, float* outputs) {
        float hidden_layer[HIDDEN_NODES];

        // 1. Calculate Hidden Layer Values
        for (int h = 0; h < HIDDEN_NODES; h++) {
            float sum = b_hidden[h]; // Start with bias
            for (int i = 0; i < INPUT_NODES; i++) {
                sum += inputs[i] * w_hidden[i][h]; // Input * Weight
            }
            hidden_layer[h] = relu(sum); // Apply Activation
        }

        // 2. Calculate Output Layer (Systolic, Diastolic)
        for (int o = 0; o < OUTPUT_NODES; o++) {
            float sum = b_output[o];
            for (int h = 0; h < HIDDEN_NODES; h++) {
                sum += hidden_layer[h] * w_output[h][o];
            }
            // Linear activation for final regression output
            outputs[o] = sum; 
        }
    }
};

#endif