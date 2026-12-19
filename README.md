# XOR Neural Network From Scratch

Build your first neural network in Python, step by step.
No PyTorch. No TensorFlow. Only NumPy.

## Problem: Stair Light
A stair light has 2 switches: Bottom and Top.
Light is ON when exactly one switch is ON.

| Bottom | Top | Light |
|---|---|---|
| 0 | 0 | 0 OFF |
| 0 | 1 | 1 ON |
| 1 | 0 | 1 ON |
| 1 | 1 | 0 OFF |

This is the XOR problem. A single neuron cannot learn it.
We need a hidden layer.

## Network
Input (2) -> Hidden (2) -> Output (1)
Activation: Sigmoid
Training: Backpropagation, 10000 epochs

## Result
Before training: [0.39 0.33 0.32 0.29]
After training: [0. 1. 1. 0.]

## How to Run
1. Download ZIP or clone:
git clone https://github.com/waheedhanfy-sudo/xor-neural-network.git
cd xor-neural-network

2. Install libraries:
pip install -r requirements.txt

3. Train model:
python xor.py

4. Run app:
streamlit run app.py

## Files
- xor.py - Training code from scratch
- app.py - Streamlit stair light app
- weights.npz - Trained weights
- requirements.txt - Libraries list

## Tech Stack
Python, NumPy, Streamlit