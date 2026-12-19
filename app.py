import streamlit as st
import numpy as np

# Load trained weights
data = np.load("weights.npz")
W1, b1, W2, b2 = data["W1"], data["b1"], data["W2"], data["b2"]

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def predict(bottom, top):
    X = np.array([[bottom, top]], dtype=float)
    h = sigmoid(X @ W1 + b1)
    p = sigmoid(h @ W2 + b2)
    return p[0][0]

st.title("XOR Neural Network")
st.write("Stair Light Problem - Neural Network From Scratch")
st.write("Turn the switches ON / OFF and see the light.")

bottom = st.checkbox("Bottom Switch")
top = st.checkbox("Top Switch")

bottom_val = 1 if bottom else 0
top_val = 1 if top else 0

prob = predict(bottom_val, top_val)

st.write(f"Bottom: {bottom_val} | Top: {top_val}")
st.write(f"Model probability: {prob:.2f}")

if prob > 0.5:
    st.success("💡 LIGHT ON")
else:
    st.error("⚫ LIGHT OFF")

st.write("---")
st.write("Truth Table: 0,0 = OFF | 0,1 = ON | 1,0 = ON | 1,1 = OFF")