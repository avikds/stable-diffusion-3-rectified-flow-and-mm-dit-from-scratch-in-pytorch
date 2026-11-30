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

