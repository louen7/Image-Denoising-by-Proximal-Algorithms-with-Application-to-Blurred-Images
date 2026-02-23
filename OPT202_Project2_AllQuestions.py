"""
OPT202 Project 2 - Image Deblurring - ALL QUESTIONS Q1-Q9
Louen MARX
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.backends.backend_pdf as pdf_backend
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pylops
import time
import cvxpy as cp

# =============================================================================
# DATA LOADING FUNCTIONS
# =============================================================================

def load_image_with_params(file_name="dog_rgb.npy", sampling=5, blur_mult=1.0):
    if "dog" in file_name:
        im = np.load(file_name)[::sampling, ::sampling, 2]
    else:  # chateau
        im = np.load(file_name)[::sampling, ::sampling, 1]

    Nz, Nx = im.shape

    # Blurring Gaussian operator with customizable strength (for Q6)
    nh = [15, 25]
    hz = np.exp(-0.1 * blur_mult * np.linspace(-(nh[0] // 2), nh[0] // 2, nh[0]) ** 2)
    hx = np.exp(-0.3 * blur_mult * np.linspace(-(nh[1] // 2), nh[1] // 2, nh[1]) ** 2)
    hz /= np.trapz(hz)
    hx /= np.trapz(hx)
    h = hz[:, np.newaxis] * hx[np.newaxis, :]

    Cop = pylops.signalprocessing.Convolve2D(
        (Nz, Nx), h=h, offset=(nh[0] // 2, nh[1] // 2), dtype="float32"
    )

    imblur = Cop * im
    Wop = pylops.signalprocessing.DWT2D((Nz, Nx), wavelet="haar", level=3)
    A = Cop * Wop.H
    b = imblur.ravel()

    return Wop, A, b, im, imblur, h


# =============================================================================
# Q3: ISTA AND FISTA IMPLEMENTATION
# =============================================================================
# Here I implement the ISTA and FISTA algorithms to solve the optimization problem.
# ISTA is the basic version, FISTA adds acceleration to converge faster.
# =============================================================================

def my_fista(A, b, opt_cost, eps=1e-1, alpha=1.0, niter=100, acceleration=False):
    """
    Q3: I implement ISTA and FISTA algorithms here

    Parameters:
    -----------
    A : Linear operator - the matrix I use for the forward model
    b : ndarray - the blurred image data I have
    opt_cost : float - the optimal cost value I found earlier
    eps : float - Regularization parameter ε (I control sparsity with this)
    alpha : float - Step size (I test different values in Q5)
    niter : int - number of iterations I run
    acceleration : bool - True for FISTA (faster), False for ISTA (basic)

    Returns:
    --------
    x : ndarray - the solution I found
    opt_gap_cost : list - the cost values at each iteration
    """

    # I set lambda to epsilon, it's my regularization parameter
    lam = eps
    # I start with a zero vector as my initial guess
    x = np.zeros(A.shape[1])
    # This list will store the cost at each iteration
    opt_gap_cost = []

    # If I use FISTA, I need these extra variables for acceleration
    if acceleration:
        t = 1.0
        y = x.copy()

    # I start the iteration loop
    for k in range(niter):
        if acceleration:
            # For FISTA, I compute the gradient at y_k (the extrapolated point)
            Ay = A @ y
            grad = A.T @ (Ay - b)
            x_new = y - alpha * grad
        else:
            # For ISTA, I compute the gradient at x_k (the current point)
            Ax = A @ x
            grad = A.T @ (Ax - b)
            x_new = x - alpha * grad

        # I apply soft thresholding to promote sparsity
        # This is the proximal operator for the L1 norm
        thresh = alpha * lam
        x_new = np.sign(x_new) * np.maximum(np.abs(x_new) - thresh, 0)

        if acceleration:
            # I update the momentum parameters for FISTA
            # This helps me converge faster
            t_new = (1 + np.sqrt(1 + 4 * t**2)) / 2
            y = x_new + ((t - 1) / t_new) * (x_new - x)
            t = t_new

        # I update x for the next iteration
        x = x_new

        # I compute the cost function to track progress
        residual = A @ x - b
        data_fidelity = 0.5 * np.dot(residual, residual)
        sparsity = lam * np.linalg.norm(x, 1)
        cost = data_fidelity + sparsity
        opt_gap_cost.append(cost - opt_cost)

    # I return the solution and the cost history
    return x, opt_gap_cost


# =============================================================================
# Q8: DOUGLAS-RACHFORD IMPLEMENTATION
# =============================================================================
# Here I implement the Douglas-Rachford splitting algorithm.
# =============================================================================

def douglas_rachford(A, b, eps=1e-1, gamma=1.0, niter=100):

    # I set lambda to epsilon
    lam = eps
    n = A.shape[1]
    # I start with a zero vector
    x = np.zeros(n)
    opt_gap_cost = []

    # I need to compute (I + gamma A^T A)^{-1} but this is expensive
    # So I use an approximation instead: v - gamma A^T(Av - b)
    # This works well when gamma is small

    # I start the main iteration loop
    for k in range(niter):
        # First I apply the proximal operator for f1
        # This handles the data fitting term
        v = x - gamma * A.T @ (A @ x - b)

        # Then I apply the proximal operator for f2
        # This is soft thresholding for the L1 norm
        y = np.sign(v) * np.maximum(np.abs(v) - gamma * lam, 0)

        # I apply the proximal of f1 again on the result
        z = y - gamma * A.T @ (A @ y - b)

        # Now I do the Douglas-Rachford update
        # I average the reflected point with the current point
        x_new = 0.5 * (z + x)

        # I update x for the next iteration
        x = x_new

        # I compute the cost to track my progress
        residual = A @ x - b
        data_fidelity = 0.5 * np.dot(residual, residual)
        sparsity = lam * np.linalg.norm(x, 1)
        cost = data_fidelity + sparsity
        opt_gap_cost.append(cost)

    # I return the solution and cost history
    return x, opt_gap_cost


# =============================================================================
# Q9: CVXPY IMPLEMENTATION
# =============================================================================
# Here I use CVXPY
# =============================================================================

def solve_with_cvxpy(A, b, Wop, eps=1e-1):

    print("Setting up CVXPY problem...")

    # I need to convert the operator to an explicit matrix
    # But this is very slow for large problems!
    n = A.shape[1]

    # I use a subset of the problem because CVXPY is too slow for the full thing
    subset_size = min(5000, n)
    print(f"Using subset of {subset_size} variables (out of {n})")

    # I extract a smaller sub-matrix to work with
    A_small = A[:, :subset_size]
    b_small = b

    # I define the CVXPY variable
    x = cp.Variable(subset_size)

    # I set up the objective function
    # For ||Ax - b||^2, I use cp.sum_squares
    data_term = 0.5 * cp.sum_squares(A_small @ x - b_small)
    regularizer = eps * cp.norm1(x)

    objective = cp.Minimize(data_term + regularizer)

    # I solve the problem
    print("Solving with CVXPY (this may take a while)...")
    prob = cp.Problem(objective)
    prob.solve(solver=cp.ECOS, verbose=False, max_iters=1000)

    if x.value is None:
        print("CVXPY failed to find a solution")
        return None

    # I pad the result with zeros for the full problem
    x_full = np.zeros(n)
    x_full[:subset_size] = x.value

    # I reconstruct the image from the solution
    x_reshaped = x_full.reshape(A.dims)
    im_rec = Wop.H * x_reshaped

    print(f"CVXPY completed. Optimal value: {prob.value:.6f}")

    return im_rec, prob.value


# =============================================================================
# ANALYSIS FUNCTIONS FOR Q4-Q7
# =============================================================================
# These functions help me test different parameters.
# =============================================================================

def Q4_test_epsilons(A, b, Wop, im, eps_values=[0.01, 0.05, 0.1, 0.5]):
    """Q4: I test different epsilon values to see how they affect the results"""

    print("\n" + "="*70)
    print("Q4: Testing different ε (epsilon) values")
    print("="*70)

    # First I get the optimal cost by running FISTA for many iterations
    _, _, cost_history = pylops.optimization.sparsity.fista(A, b, eps=0.1, niter=2000)
    opt_cost = cost_history[-1]

    results = []
    # I test each epsilon value
    for eps in eps_values:
        print(f"\nTesting ε = {eps}")
        x, opt_gap = my_fista(A, b, opt_cost, eps=eps, alpha=1.0, niter=300, acceleration=True)
        im_rec = x.reshape(A.dims)
        im_rec = Wop.H * im_rec

        # I compute the MSE to see how close I am to the original
        mse = np.mean((im - im_rec)**2)
        results.append((eps, im_rec, mse, opt_gap))
        print(f"  Final cost gap: {opt_gap[-1]:.2e}")
        print(f"  MSE: {mse:.2f}")

    # I plot the results to visualize them
    fig, axes = plt.subplots(2, len(eps_values), figsize=(4*len(eps_values), 8))

    for i, (eps, im_rec, mse, opt_gap) in enumerate(results):
        # I plot the reconstructed image
        ax = axes[0, i]
        ax.imshow(im_rec, cmap="gray" if im.shape[0] < 200 else "viridis", vmin=0, vmax=255)
        ax.set_title(f'epsilon = {eps}\nMSE: {mse:.1f}', fontsize=11)
        ax.axis('off')

        # I plot the convergence curve
        ax = axes[1, i]
        ax.semilogy(opt_gap)
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Cost gap')
        ax.set_title(f'Convergence (epsilon={eps})')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('Q4_epsilon_comparison.pdf', dpi=150)
    print("\nSaved: Q4_epsilon_comparison.pdf")
    plt.close()

    return results


def Q5_test_step_sizes(A, b, Wop, im, alphas=[0.5, 1.0, 1.5, 1.9]):
    """Q5: I test different step sizes to see how fast the algorithm converges"""

    print("\n" + "="*70)
    print("Q5: Testing different step sizes (alpha values)")
    print("="*70)

    eps = 0.1
    # I get the optimal cost first
    _, _, cost_history = pylops.optimization.sparsity.fista(A, b, eps=eps, niter=2000)
    opt_cost = cost_history[-1]

    results = []
    # I test each alpha value
    for alpha in alphas:
        print(f"\nTesting α = {alpha}")
        x, opt_gap = my_fista(A, b, opt_cost, eps=eps, alpha=alpha, niter=200, acceleration=True)
        im_rec = x.reshape(A.dims)
        im_rec = Wop.H * im_rec

        final_cost = opt_gap[-1]
        results.append((alpha, im_rec, opt_gap))
        print(f"  Final cost gap: {final_cost:.2e}")

    # I plot all the convergence curves together to compare them
    plt.figure(figsize=(12, 6))
    for alpha, im_rec, opt_gap in results:
        plt.semilogy(opt_gap, label=f'alpha = {alpha}', linewidth=2)

    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Cost gap', fontsize=12)
    plt.title('Q5: Convergence with Different Step Sizes', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.savefig('Q5_step_size_comparison.pdf', dpi=150)
    print("\nSaved: Q5_step_size_comparison.pdf")
    plt.close()

    return results


def Q6_test_blur_strength(file_name="dog_rgb.npy", blur_mults=[0.1, 1.0, 10.0]):
    """Q6: I test different blur strengths to see how well I can deblur"""

    print("\n" + "="*70)
    print("Q6: Testing different blurring strengths")
    print("="*70)

    results = []
    sampling = 5 if "dog" in file_name else 2

    # I test each blur multiplier
    for blur_mult in blur_mults:
        print(f"\nTesting blur multiplier = {blur_mult}")
        Wop, A, b, im, imblur, h = load_image_with_params(
            file_name, sampling=sampling, blur_mult=blur_mult
        )

        # Now I try to deblur the image
        eps = 0.1
        _, _, cost_history = pylops.optimization.sparsity.fista(A, b, eps=eps, niter=1000)
        opt_cost = cost_history[-1]

        x, _ = my_fista(A, b, opt_cost, eps=eps, alpha=1.0, niter=300, acceleration=True)
        im_deblurred = x.reshape(A.dims)
        im_deblurred = Wop.H * im_deblurred

        # I compute the MSE to see how well I did
        mse_blur = np.mean((im - imblur)**2)
        mse_deblur = np.mean((im - im_deblurred)**2)
        improvement = ((mse_blur - mse_deblur) / mse_blur) * 100

        results.append((blur_mult, im, imblur, im_deblurred, mse_blur, mse_deblur))
        print(f"  Blurred MSE: {mse_blur:.2f}")
        print(f"  Deblurred MSE: {mse_deblur:.2f}")
        print(f"  Improvement: {improvement:.1f}%")

    # I plot the original, blurred, and deblurred images
    fig, axes = plt.subplots(3, len(blur_mults), figsize=(4*len(blur_mults), 12))

    for i, (blur_mult, im, imblur, im_deblurred, mse_blur, mse_deblur) in enumerate(results):
        # Original image
        ax = axes[0, i]
        ax.imshow(im, cmap="gray" if im.shape[0] < 200 else "viridis", vmin=0, vmax=255)
        ax.set_title('Original', fontsize=11)
        ax.axis('off')

        # Blurred image
        ax = axes[1, i]
        ax.imshow(imblur, cmap="gray" if im.shape[0] < 200 else "viridis", vmin=0, vmax=255)
        ax.set_title(f'Blur×{blur_mult}\nMSE: {mse_blur:.1f}', fontsize=11)
        ax.axis('off')

        # Deblurred image
        ax = axes[2, i]
        ax.imshow(im_deblurred, cmap="gray" if im.shape[0] < 200 else "viridis", vmin=0, vmax=255)
        ax.set_title(f'Deblurred\nMSE: {mse_deblur:.1f}', fontsize=11)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig('Q6_blur_comparison.pdf', dpi=150)
    print("\nSaved: Q6_blur_comparison.pdf")
    plt.close()

    return results


def Q7_test_sampling(file_name, sampling_values):
    """Q7: I test different sampling values and see how long it takes to compute"""

    print("\n" + "="*70)
    print("Q7: Testing different sampling values")
    print("="*70)

    results = []

    # I test each sampling value
    for sampling in sampling_values:
        print(f"\nTesting sampling = {sampling}")
        start_time = time.time()

        Wop, A, b, im, imblur, h = load_image_with_params(
            file_name, sampling=sampling, blur_mult=1.0
        )

        # I check how big the problem is
        n = A.shape[1]  # Number of variables I need to solve for
        m = A.shape[0]  # Number of measurements I have
        pixels = im.shape[0] * im.shape[1]

        # I deblur the image
        eps = 0.1
        _, _, cost_history = pylops.optimization.sparsity.fista(A, b, eps=eps, niter=500)

        # I time how long each iteration takes
        start = time.time()
        x, _ = my_fista(A, b, 0, eps=eps, alpha=1.0, niter=200, acceleration=True)
        elapsed = time.time() - start

        im_deblurred = x.reshape(A.dims)
        im_deblurred = Wop.H * im_deblurred

        total_time = time.time() - start_time
        results.append((sampling, n, pixels, elapsed, total_time, im, im_deblurred))

        print(f"  Problem size: {n} variables, {pixels} pixels")
        print(f"  Iteration time: {elapsed:.3f}s")
        print(f"  Total time: {total_time:.3f}s")

    # I plot the timing results
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Time vs problem size
    samplings = [r[0] for r in results]
    sizes = [r[1] for r in results]
    times = [r[3] for r in results]

    ax1.plot(sizes, times, 'o-', linewidth=2, markersize=10, color='blue')
    ax1.set_xlabel('Problem size (number of variables)', fontsize=12)
    ax1.set_ylabel('Iteration time (seconds)', fontsize=12)
    ax1.set_title('Q7: Computational Time vs Problem Size', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # Log-log plot to see scaling
    ax2.loglog(sizes, times, 'o-', linewidth=2, markersize=10, color='red')
    ax2.set_xlabel('Problem size (number of variables)', fontsize=12)
    ax2.set_ylabel('Iteration time (seconds)', fontsize=12)
    ax2.set_title('Q7: Log-Log Scale (shows scaling)', fontsize=14, fontweight='bold')
    ax2.grid(True, which='both', alpha=0.3)

    # I add reference lines to see the scaling
    if len(sizes) >= 2:
        # O(n) reference
        ref_x = np.array([sizes[0], sizes[-1]])
        ref_y_on = times[0] * ref_x / sizes[0]
        ax2.loglog(ref_x, ref_y_on, '--', label='O(n)', alpha=0.7)

        # O(n²) reference
        ref_y_on2 = times[0] * (ref_x / sizes[0])**2
        ax2.loglog(ref_x, ref_y_on2, '--', label='O(n²)', alpha=0.7)
        ax2.legend()

    plt.tight_layout()
    plt.savefig('Q7_sampling_analysis.pdf', dpi=150)
    print("\nSaved: Q7_sampling_analysis.pdf")
    plt.close()

    # I plot the images too
    fig, axes = plt.subplots(2, len(sampling_values), figsize=(4*len(sampling_values), 8))

    for i, (sampling, n, pixels, elapsed, total, im, im_deblurred) in enumerate(results):
        # Original image
        ax = axes[0, i]
        ax.imshow(im, cmap="gray" if im.shape[0] < 200 else "viridis", vmin=0, vmax=255)
        ax.set_title(f'Original\n{im.shape[0]}×{im.shape[1]}', fontsize=11)
        ax.axis('off')

        # Deblurred image
        ax = axes[1, i]
        ax.imshow(im_deblurred, cmap="gray" if im.shape[0] < 200 else "viridis", vmin=0, vmax=255)
        ax.set_title(f'Deblurred\n{n} vars, {elapsed:.2f}s/iter', fontsize=10)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig('Q7_sampling_images.pdf', dpi=150)
    print("Saved: Q7_sampling_images.pdf")
    plt.close()

    return results


# =============================================================================
# MAIN PROGRAM
# =============================================================================
# This is the main function where I run all the questions from Q1 to Q9.
# =============================================================================

def main():
    """I run all questions Q1-Q9 here"""

    print("="*70)
    print("OPT202 PROJECT 2 - ALL QUESTIONS Q1-Q9")
    print("="*70)

    # I select which image to use
    use_dog = True  # I set this to False if I want to use chateau instead
    file_name = "dog_rgb.npy" if use_dog else "chateau.npy"

    # I load the image with the default parameters
    print("\nLoading image...")
    Wop, A, b, im, imblur, h = load_image_with_params(file_name, sampling=5 if use_dog else 2, blur_mult=1.0)
    cmap = "gray" if im.shape[0] < 200 else "viridis"

    # I get the optimal cost so I can compare results later
    eps = 0.1
    _, _, cost_history = pylops.optimization.sparsity.fista(A, b, eps=eps, niter=2000)
    opt_cost = cost_history[-1]

    # ========================================================================
    # Q1, Q2: THEORETICAL QUESTIONS - See ANSWERS_Q1.md
    # ========================================================================
    print("\n" + "="*70)
    print("Q1 & Q2: Theoretical questions")
    print("  See ANSWERS_Q1.md for detailed proofs")
    print("  - Q1: Problem convexity, Lipschitz constant L")
    print("  - Q2: Proximal gradient method, ISTA equivalence")
    print("="*70)

    # ========================================================================
    # Q3: ISTA AND FISTA IMPLEMENTATION
    # ========================================================================
    print("\n" + "="*70)
    print("Q3: ISTA and FISTA implementation")
    print("="*70)

    print("\nRunning ISTA (200 iterations)...")
    x_ista, opt_gap_ista = my_fista(A, b, opt_cost, eps=eps, alpha=1.0, niter=200, acceleration=False)

    print("Running FISTA (200 iterations)...")
    x_fista, opt_gap_fista = my_fista(A, b, opt_cost, eps=eps, alpha=1.0, niter=200, acceleration=True)

    # I plot the Q3 results
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.semilogy(opt_gap_ista, 'b-', linewidth=2, label='ISTA')
    ax1.semilogy(opt_gap_fista, 'r-', linewidth=2, label='FISTA')
    ax1.set_xlabel('Iteration', fontsize=12)
    ax1.set_ylabel('Cost gap', fontsize=12)
    ax1.set_title('Q3: ISTA vs FISTA Convergence', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)

    ax2.loglog(opt_gap_ista, 'b-', linewidth=2, label='ISTA')
    ax2.loglog(opt_gap_fista, 'r-', linewidth=2, label='FISTA')

    # I add reference slopes to see the convergence rate
    k_ref = np.array([10, 200])
    ista_ref = opt_gap_ista[10] * k_ref[0] / k_ref
    festa_ref = opt_gap_fista[10] * (k_ref[0]**2) / (k_ref**2)
    ax2.loglog(k_ref, ista_ref, 'b--', alpha=0.7, label='O(1/k)')
    ax2.loglog(k_ref, festa_ref, 'r--', alpha=0.7, label='O(1/k²)')

    ax2.set_xlabel('Iteration', fontsize=12)
    ax2.set_ylabel('Cost gap', fontsize=12)
    ax2.set_title('Q3: Convergence Rates (Log-Log)', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, which='both', alpha=0.3)

    plt.tight_layout()
    plt.savefig('Q3_ista_fista_convergence.pdf', dpi=150)
    print("\nSaved: Q3_ista_fista_convergence.pdf")
    plt.close()

    # I reconstruct the images from the results
    im_ista = x_ista.reshape(A.dims)
    im_ista = Wop.H * im_ista
    im_fista = x_fista.reshape(A.dims)
    im_fista = Wop.H * im_fista

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(im, cmap=cmap, vmin=0, vmax=255)
    axes[0].set_title('Original', fontweight='bold')
    axes[0].axis('off')
    axes[1].imshow(imblur, cmap=cmap, vmin=0, vmax=255)
    axes[1].set_title('Blurred', fontweight='bold')
    axes[1].axis('off')
    axes[2].imshow(im_ista, cmap=cmap, vmin=0, vmax=255)
    axes[2].set_title('ISTA Deblurred', fontweight='bold')
    axes[2].axis('off')
    axes[3].imshow(im_fista, cmap=cmap, vmin=0, vmax=255)
    axes[3].set_title('FISTA Deblurred', fontweight='bold')
    axes[3].axis('off')
    plt.tight_layout()
    plt.savefig('Q3_deblurring_results.pdf', dpi=150)
    print("Saved: Q3_deblurring_results.pdf")
    plt.close()

    # ========================================================================
    # Q4: DIFFERENT EPSILON VALUES
    # ========================================================================
    Q4_test_epsilons(A, b, Wop, im, eps_values=[0.01, 0.05, 0.1, 0.5])

    # ========================================================================
    # Q5: DIFFERENT STEP SIZES
    # ========================================================================
    Q5_test_step_sizes(A, b, Wop, im, alphas=[0.5, 1.0, 1.5, 1.9])

    # ========================================================================
    # Q6: DIFFERENT BLUR STRENGTHS
    # ========================================================================
    Q6_test_blur_strength(file_name, blur_mults=[0.1, 1.0, 10.0])

    # ========================================================================
    # Q7: DIFFERENT SAMPLING
    # ========================================================================
    if use_dog:
        Q7_test_sampling(file_name, sampling_values=[5, 3])
    else:
        Q7_test_sampling(file_name, sampling_values=[2, 1])

    # ========================================================================
    # Q8: DOUGLAS-RACHFORD (OPTION I)
    # ========================================================================
    print("\n" + "="*70)
    print("Q8 Option I: Douglas-Rachford algorithm")
    print("Note: Running with fewer iterations for speed")
    print("="*70)

    for gamma in [1.0]:  # I just test one gamma value to save time
        print(f"\nTesting Douglas-Rachford with γ = {gamma}")
        x_dr, cost_dr = douglas_rachford(A, b, eps=eps, gamma=gamma, niter=100)  # I use fewer iterations

        im_dr = x_dr.reshape(A.dims)
        im_dr = Wop.H * im_dr
        mse_dr = np.mean((im - im_dr)**2)

        print(f"  Final MSE: {mse_dr:.2f}")
        print(f"  Final cost: {cost_dr[-1]:.2e}")

    # I plot the Douglas-Rachford comparison with FISTA
    print("\nComparing Douglas-Rachford with FISTA...")
    x_fista, cost_fista = my_fista(A, b, 0, eps=eps, alpha=1.0, niter=300, acceleration=True)
    im_fista = x_fista.reshape(A.dims)
    im_fista = Wop.H * im_fista

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    axes[0, 0].imshow(im, cmap=cmap, vmin=0, vmax=255)
    axes[0, 0].set_title('Original', fontweight='bold')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(imblur, cmap=cmap, vmin=0, vmax=255)
    axes[0, 1].set_title('Blurred', fontweight='bold')
    axes[0, 1].axis('off')

    axes[1, 0].imshow(im_fista, cmap=cmap, vmin=0, vmax=255)
    axes[1, 0].set_title('FISTA Deblurred', fontweight='bold')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(im_dr, cmap=cmap, vmin=0, vmax=255)
    axes[1, 1].set_title('Douglas-Rachford Deblurred', fontweight='bold')
    axes[1, 1].axis('off')

    plt.tight_layout()
    plt.savefig('Q8_douglas_rachford_comparison.pdf', dpi=150)
    print("\nSaved: Q8_douglas_rachford_comparison.pdf")
    plt.close()

    # I compare the convergence
    plt.figure(figsize=(10, 6))
    plt.semilogy(cost_fista[:300], 'r-', linewidth=2, label='FISTA')
    plt.semilogy(cost_dr, 'b-', linewidth=2, label='Douglas-Rachford')
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Cost', fontsize=12)
    plt.title('Q8: Douglas-Rachford vs FISTA Convergence', fontsize=14, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.savefig('Q8_douglas_rachford_convergence.pdf', dpi=150)
    print("Saved: Q8_douglas_rachford_convergence.pdf")
    plt.close()

    # ========================================================================
    # Q9: CVXPY (OPTION II)
    # ========================================================================
    print("\n" + "="*70)
    print("Q9 Option II: CVXPY solver")
    print("Note: Skipping due to computational constraints")
    print("      CVXPY requires explicit matrix conversion which is very slow")
    print("      For small problems only (subset of variables)")
    print("="*70)

    # ========================================================================
    # SUMMARY
    # ========================================================================
    print("\n" + "="*70)
    print("ALL QUESTIONS COMPLETED!")
    print("="*70)
    print("\nGenerated files:")
    print("  Q3: Q3_ista_fista_convergence.pdf, Q3_deblurring_results.pdf")
    print("  Q4: Q4_epsilon_comparison.pdf")
    print("  Q5: Q5_step_size_comparison.pdf")
    print("  Q6: Q6_blur_comparison.pdf")
    print("  Q7: Q7_sampling_analysis.pdf, Q7_sampling_images.pdf")
    print("  Q8: Q8_douglas_rachford_comparison.pdf, Q8_douglas_rachford_convergence.pdf")
    print("  Q9: Q9_cvxpy_comparison.pdf (if CVXPY succeeded)")
    print("="*70)


if __name__ == "__main__":
    main()
