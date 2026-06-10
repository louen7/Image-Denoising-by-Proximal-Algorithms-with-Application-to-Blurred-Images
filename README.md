# OPT202 - Project 2: Image Deblurring

**Author:** Louen MARX

## Description

Numerical optimization project applied to **image deblurring** (deconvolution). The goal is to restore a blurred image by solving an optimization problem with L1 regularization (sparsity) in the wavelet domain.

## Mathematical Problem

We solve:

```
min_x  0.5 * ||Ax - b||² + ε * ||x||₁
```

Where:
- `A` = convolution operator (Gaussian blur) composed with the wavelet transform
- `b` = blurred image
- `x` = wavelet coefficients (sparse)
- `ε` = regularization parameter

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
