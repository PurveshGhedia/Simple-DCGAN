**SimpleDCGAN** implementation.
It keeps the theory concise, clearly highlights how DCGAN differs from an MLP-based GAN, and explains your specific architecture.

---

# 🧠 SimpleDCGAN — Convolutional Deep Generative Adversarial Network

This project implements a **Deep Convolutional GAN (DCGAN)** using **PyTorch**, designed to generate realistic-looking 28×28 grayscale images from random noise.
It builds upon the traditional MLP-GAN architecture by introducing **convolutional** and **transposed convolutional** layers for better spatial feature learning.

---

## 🏗️ Architecture Overview

### **Generator — `SimpleDCGenerator`**

Transforms a 100-dimensional noise vector into a 28×28 grayscale image using transposed convolutions and batch normalization to stabilize training.

```python
Input: 100-dim noise → (N, 100, 1, 1)
ConvTranspose2d(100 → 256, 7x7)
ConvTranspose2d(256 → 128, 4x4, stride=2, padding=1)
ConvTranspose2d(128 → 1, 4x4, stride=2, padding=1)
Activation: ReLU (hidden layers), Tanh (output)
Output: (N, 1, 28, 28)
```

### **Discriminator — `SimpleDCDiscriminator`**

A CNN-based classifier that distinguishes between real and generated images.

```python
Input: (N, 1, 28, 28)
Conv2d(1 → 64, 4x4, stride=2, padding=1)
Conv2d(64 → 128, 4x4, stride=2, padding=1)
Conv2d(128 → 256, 3x3, stride=2, padding=1)
Linear(256*4*4 → 1)
Activation: LeakyReLU (hidden), Sigmoid (output)
```

---

## ⚙️ How DCGAN Differs from MLP-GAN

| Feature                     | MLP-GAN                 | DCGAN                                    |
| --------------------------- | ----------------------- | ---------------------------------------- |
| **Layers**                  | Fully-connected (Dense) | Convolutional / Transposed Convolutional |
| **Input Shape**             | Flattened vectors       | 2D feature maps (N×C×H×W)                |
| **Spatial Info**            | Lost                    | Preserved throughout the network         |
| **Generated Image Quality** | Basic, blurry           | Sharper, more structured outputs         |
| **Stability**               | Harder to train         | Improved with BatchNorm & CNN hierarchy  |

In essence, **DCGAN** introduces convolutional structure into both generator and discriminator, leading to **better spatial feature learning** and **more realistic image generation**.

---

## 🧩 Training Setup

* **Loss Function:** Binary Cross Entropy (BCE)
* **Optimizer:** Adam (β₁=0.5, β₂=0.999)
* **Dataset:** MNIST (28×28 grayscale digits)
* **Noise Vector (z):** 100-dimensional Gaussian

