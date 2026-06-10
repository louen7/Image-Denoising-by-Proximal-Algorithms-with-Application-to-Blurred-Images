# OPT202 - Project 2: Image Deblurring

**Author:** Louen MARX

## Description

This project is part of the **OPT202 - Optimization** course and focuses on **image deblurring** through numerical optimization techniques.

When an image is captured through an imperfect optical system (camera shake, out-of-focus lens, atmospheric turbulence), it gets blurred. The goal of this project is to **reverse this process** and recover the original sharp image from the blurred observation.

The approach relies on modeling the blur as a **2D Gaussian convolution**, then formulating the restoration as a **sparse optimization problem** in the wavelet domain. Natural images have sparse representations in wavelet bases, which makes L1 regularization an effective tool for enforcing sparsity and recovering clean images.

Several iterative optimization algorithms are implemented and compared:

- **ISTA** (Iterative Shrinkage-Thresholding Algorithm): a proximal gradient method that combines gradient descent with soft-thresholding to handle the L1 term.
- **FISTA** (Fast ISTA): an accelerated version of ISTA using Nesterov momentum, achieving O(1/k^2) convergence instead of O(1/k).
- **Douglas-Rachford splitting**: an operator splitting method that handles the two terms of the objective function separately, useful for more complex composite problems.
- **CVXPY**: a general-purpose convex optimization solver used as a reference for validating the results.

The project also includes a thorough **parametric study**: the impact of the regularization parameter (epsilon), the gradient step size (alpha), the blur intensity, and the image resolution on both the quality of restoration and computational cost are analyzed systematically.

## Mathematical Problem

We solve the following L1-regularized least-squares problem:

```
min_x  0.5 * ||Ax - b||² + ε * ||x||₁
```

Where:
- `A` = linear operator combining the Gaussian blur convolution and the inverse wavelet transform (A = Conv * W^H)
- `b` = observed blurred image (flattened into a vector)
- `x` = wavelet coefficients of the image to recover (promoted to be sparse)
- `ε` = regularization parameter controlling the trade-off between data fidelity and sparsity

The first term ensures that the reconstructed image is consistent with the observed blurred data. The second term enforces sparsity in the wavelet domain, which acts as a prior on natural images and helps recover sharp details.

## Implemented Algorithms

| Question | Algorithm | Description |
|----------|-----------|-------------|
| Q1-Q2 | Theory | Convexity, Lipschitz constant, proximal method |
| Q3 | ISTA / FISTA | Proximal gradient with and without acceleration (Nesterov) |
| Q4 | ε Analysis | Impact of the regularization parameter on quality |
| Q5 | Step size Analysis | Impact of the gradient step (alpha) on convergence |
| Q6 | Blur Analysis | Robustness to different blur intensities |
| Q7 | Scaling Analysis | Computation time vs image size |
| Q8 | Douglas-Rachford | Splitting algorithm (option I) |
| Q9 | CVXPY | Convex solver (option II) |

## Installation

```bash
pip install numpy matplotlib pylops cvxpy
```

## Usage

```bash
python OPT202_Project2_AllQuestions.py
```

Images must be in `.npy` format in the same directory:
- `dog_rgb.npy`
- `chateau.npy`

## Generated Files

The script produces PDF files with the results:

- `Q3_ista_fista_convergence.pdf` - ISTA vs FISTA convergence
- `Q3_deblurring_results.pdf` - Restored images
- `Q4_epsilon_comparison.pdf` - Epsilon comparison
- `Q5_step_size_comparison.pdf` - Step size comparison
- `Q6_blur_comparison.pdf` - Blur intensity comparison
- `Q7_sampling_analysis.pdf` - Computation time analysis
- `Q8_douglas_rachford_comparison.pdf` - Douglas-Rachford vs FISTA

## Dependencies

- `numpy`
- `matplotlib`
- `pylops`
- `cvxpy`
