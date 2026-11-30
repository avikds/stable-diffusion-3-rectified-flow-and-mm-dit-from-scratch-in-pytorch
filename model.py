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

