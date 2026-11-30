"""
Stable Diffusion 3: Rectified Flow and MM-DiT from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - path_coefficients
import torch

def path_coefficients(t, kind="rf"):
    """
    Return (a, b, da, db) for the interpolation path:

        z_t = a_t * x_0 + b_t * eps

    Supported schedules:
        - "rf": Rectified Flow (straight-line schedule)
        - "cos": Cosine (quarter-circle schedule)

    Args:
        t (torch.Tensor or scalar): Timesteps in [0, 1].
        kind (str): Type of interpolation schedule.

    Returns:
        tuple: (a, b, da, db), where da and db are
               the time derivatives of a and b.
    """
    # Convert the input to a floating-point tensor while
    # preserving its device and floating-point precision.
    t = torch.as_tensor(t)

    if not torch.is_floating_point(t):
        t = t.to(dtype=torch.get_default_dtype())

    if kind == "rf":
        # Rectified Flow: linear interpolation from data to noise.
        # a_t = 1 - t, b_t = t
        one = torch.ones_like(t)

        a = one - t
        b = t

        da = -one
        db = one

    elif kind == "cos":
        # Cosine schedule: quarter-circle interpolation.
        # a_t = cos(pi * t / 2)
        # b_t = sin(pi * t / 2)
        half_pi = 0.5 * torch.pi
        angle = half_pi * t

        a = torch.cos(angle)
        b = torch.sin(angle)

        # Time derivatives of the cosine schedule.
        da = -half_pi * b
        db = half_pi * a

    else:
        raise ValueError(
            f"Unsupported path kind: {kind!r}. "
            "Expected 'rf' or 'cos'."
        )

    return a, b, da, db


def log_snr(t, kind="rf"):
    """
    Calculate the log signal-to-noise ratio (log-SNR)
    and its time derivative.

        lam  = log(a^2 / b^2)
        dlam = 2 * (da / a - db / b)

    Args:
        t (torch.Tensor or scalar): Timesteps.
        kind (str): Type of interpolation schedule.

    Returns:
        tuple: (lam, dlam)
    """
    # Obtain path coefficients and their time derivatives.
    a, b, da, db = path_coefficients(t, kind=kind)

    # Compute log-SNR using separate logarithms for
    # improved numerical stability.
    lam = 2.0 * (
        torch.log(torch.abs(a)) - torch.log(torch.abs(b))
    )

    # Compute the time derivative of log-SNR.
    dlam = 2.0 * (
        da / a - db / b
    )

    return lam, dlam

# Step 2 - eps_from_output
def eps_from_output(out, z, t, form):
    """
    Convert a network output into its equivalent noise prediction.

    Supported formulations:
        - "rf":     Rectified Flow with velocity prediction.
        - "eps/cos": Cosine schedule with noise prediction.
        - "v/cos":  Cosine schedule with velocity prediction.

    Args:
        out (torch.Tensor): Network output with shape (B, ...).
        z (torch.Tensor): Noisy input with shape (B, ...).
        t (torch.Tensor): Timesteps with shape (B,).
        form (str): Prediction formulation.

    Returns:
        torch.Tensor: Equivalent noise prediction with the same
                      shape as z.
    """
    # Validate the prediction formulation.
    if form not in ("rf", "eps/cos", "v/cos"):
        raise ValueError(
            f"Unsupported formulation: {form!r}. "
            "Expected 'rf', 'eps/cos', or 'v/cos'."
        )

    # When the network directly predicts noise, no conversion
    # is required.
    if form == "eps/cos":
        return out

    # Broadcast timesteps to match the dimensions of the noisy input.
    t = bcast(t, z)

    if form == "rf":
        # Rectified Flow: the network predicts velocity.
        # Convert velocity prediction into noise prediction.
        a, b, da, db = path_coefficients(t, kind="rf")

        # Obtain the time derivative of the log signal-to-noise ratio.
        lam, dlam = log_snr(t, kind="rf")

        # Convert velocity prediction to equivalent noise prediction:
        #
        # eps_theta = -2 / (dlam * b) *
        #             (out - (da / a) * z)
        eps = (-2.0 / (dlam * b)) * (
            out - (da / a) * z
        )

        return eps

    elif form == "v/cos":
        # Cosine schedule: the network predicts v-parameterization.
        #
        # v = a * eps - b * x0
        #
        # Convert v-prediction into noise prediction:
        # eps_theta = a * v_theta + b * z
        a, b, _, _ = path_coefficients(t, kind="cos")

        eps = a * out + b * z

        return eps

# Step 3 - formulation_loss
def formulation_loss(out, z, eps, t, form):
    """
    Compute the unified weighted noise-prediction loss.

    Supports three prediction formulations:
        - "rf":     Rectified Flow (velocity prediction).
        - "eps/cos": Cosine schedule (noise prediction).
        - "v/cos":  Cosine schedule (velocity prediction).

    The per-sample loss is:

        L = -0.5 * w_t * lambda'_t *
            ||eps_theta - eps||^2

    All computations are performed in float64 for numerical
    stability, and the final scalar is returned in the original
    dtype of the network output.

    Args:
        out (torch.Tensor): Network output with shape (B, ...).
        z (torch.Tensor): Noisy input with shape (B, ...).
        eps (torch.Tensor): Target Gaussian noise with shape (B, ...).
        t (torch.Tensor): Timesteps with shape (B,).
        form (str): Prediction formulation.

    Returns:
        torch.Tensor: Scalar mean loss (0-dimensional tensor).
    """
    # Validate the prediction formulation.
    if form not in ("rf", "eps/cos", "v/cos"):
        raise ValueError(
            f"Unsupported formulation: {form!r}. "
            "Expected 'rf', 'eps/cos', or 'v/cos'."
        )

    # Preserve the original network output dtype for the final loss.
    original_dtype = out.dtype

    # Perform all subsequent calculations in float64 to improve
    # numerical stability, particularly near t = 1.
    out = out.double()
    z = z.double()
    eps = eps.double()
    t = t.double()

    # Convert the network output into its equivalent noise prediction.
    # This reuses the implementation from Step 2.
    eps_theta = eps_from_output(out, z, t, form)

    # Select the appropriate interpolation path.
    kind = "rf" if form == "rf" else "cos"

    # Obtain the log-SNR and its time derivative.
    # This reuses the implementation from Step 1.
    lam, dlam = log_snr(t, kind=kind)

    # Compute the formulation-specific weighting factor.
    if form == "rf":
        # Rectified Flow:
        # w_t = t / (1 - t)
        w = t / (1.0 - t)

    elif form == "eps/cos":
        # Cosine noise prediction:
        # w_t = sech(lambda_t / 2)
        w = 1.0 / torch.cosh(lam / 2.0)

    else:  # form == "v/cos"
        # Cosine velocity prediction:
        # w_t = exp(-lambda_t / 2)
        w = torch.exp(-lam / 2.0)

    # Calculate the squared noise-prediction error.
    # Flatten all non-batch dimensions and sum over them so that
    # each sample contributes one scalar loss.
    squared_error = (
        (eps_theta - eps)
        .reshape(out.shape[0], -1)
        .square()
        .sum(dim=1)
    )

    # Compute the weighted loss independently for each sample.
    per_sample_loss = -0.5 * w * dlam * squared_error

    # Average over the batch and restore the original output dtype.
    loss = per_sample_loss.mean().to(dtype=original_dtype)

    return loss

# Step 4 - sample_timesteps
def sample_timesteps(n, sampler="uniform", generator=None, m=0.0, s=1.0):
    """
    Sample n training timesteps in the interval (0, 1).

    Supported sampling strategies:
        - "uniform": Uniform sampling.
        - "lognorm": Logit-normal sampling with location m and scale s.
        - "mode": Mode sampling with adjustable scale s.
        - "cosmap": Cosine-map sampling.

    Args:
        n (int): Number of timesteps to sample.
        sampler (str): Sampling strategy.
        generator (torch.Generator, optional): Random number generator
            for reproducible sampling.
        m (float): Location parameter for logit-normal sampling.
        s (float): Scale parameter for logit-normal and mode sampling.

    Returns:
        torch.Tensor: Tensor containing n timesteps in (0, 1).
    """
    # Validate the requested sampling strategy.
    valid_samplers = ("uniform", "lognorm", "mode", "cosmap")

    if sampler not in valid_samplers:
        raise ValueError(
            f"Unsupported sampler: {sampler!r}. "
            f"Expected one of {valid_samplers}."
        )

    # Logit-normal sampling uses standard normal random variables.
    if sampler == "lognorm":
        u = torch.randn(n, generator=generator)

        # Apply the location and scale transformation, followed
        # by the logistic sigmoid function.
        t = torch.sigmoid(m + s * u)

    else:
        # The remaining sampling strategies start with uniform
        # random variables in the interval [0, 1).
        u = torch.rand(n, generator=generator)

        if sampler == "uniform":
            # Standard uniform timestep sampling.
            t = u

        elif sampler == "mode":
            # Mode sampling with adjustable heavy tails.
            #
            # f_mode(u; s) = 1 - u
            #                - s * (cos(pi*u/2)^2 - 1 + u)
            t = (
                1.0
                - u
                - s * (
                    torch.cos(0.5 * torch.pi * u).square()
                    - 1.0
                    + u
                )
            )

        elif sampler == "cosmap":
            # Cosine-map timestep sampling.
            #
            # t = 1 - 1 / (tan(pi*u/2) + 1)
            t = 1.0 - 1.0 / (
                torch.tan(0.5 * torch.pi * u) + 1.0
            )

    # Keep all sampled timesteps strictly inside (0, 1).
    # This prevents numerical singularities at the endpoints.
    t = torch.clamp(t, min=1e-5, max=1.0 - 1e-5)

    return t

# Step 5 - shift_timesteps
def shift_timesteps(t, alpha):
    """
    Apply the resolution-dependent timestep shift.

    The transformation is:

        t_m = alpha * t / (1 + (alpha - 1) * t)

    Args:
        t (torch.Tensor): Timesteps of any shape.
        alpha (float): Positive shift parameter.

    Returns:
        torch.Tensor: Shifted timesteps with the same shape as t.
    """
    # Ensure that the input is a floating-point tensor.
    t = torch.as_tensor(t)

    if not torch.is_floating_point(t):
        t = t.to(dtype=torch.get_default_dtype())

    # The shift parameter must be positive.
    if alpha <= 0:
        raise ValueError("alpha must be a positive number.")

    # Apply the resolution-dependent timestep transformation.
    shifted_t = (
        alpha * t
        / (1.0 + (alpha - 1.0) * t)
    )

    return shifted_t

