"""
Stable Diffusion 3: Rectified Flow and MM-DiT from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - path_coefficients
import math
import torch
import torch.nn as nn

def bcast(t, x):
    """
    Reshape a batch of values to broadcast across the dimensions of x.

    Args:
        t: Tensor with shape (B,).
        x: Reference tensor with shape (B, ...).

    Returns:
        Tensor with shape (B, 1, 1, ...).
    """
    return t.reshape(-1, *([1] * (x.dim() - 1)))


def timestep_embedding(t, dim, max_period=10000.0):
    """
    Sinusoidal embedding of timesteps.

    Args:
        t: Tensor of shape (B,) containing timesteps.
        dim: Embedding dimension.
        max_period: Maximum period for the frequency calculation.

    Returns:
        Tensor of shape (B, dim).
    """
    half = dim // 2

    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(half, dtype=torch.float32)
        / half
    )

    args = 1000.0 * t.float()[:, None] * freqs[None]

    return torch.cat(
        [torch.cos(args), torch.sin(args)],
        dim=-1
    )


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

# Step 6 - text_conditioning
def text_conditioning(tokens, encoders, drop_p=0.0, generator=None):
    """
    Combine outputs from three frozen text encoders:
    CLIP-L, OpenCLIP bigG, and T5.

    The pooled CLIP representations are concatenated to form c_vec.

    The CLIP hidden states are concatenated along the feature dimension,
    right-padded to match the T5 hidden dimension, and then concatenated
    with the T5 hidden states along the sequence dimension to form c_ctxt.

    Caption dropout is independently applied to each encoder's output.

    Args:
        tokens (torch.Tensor): Token IDs with shape (B, L).
        encoders (tuple): Tuple containing (clip_l, clip_g, t5).
        drop_p (float): Probability of dropping each encoder's output.
        generator (torch.Generator, optional): Random generator for
            reproducible caption dropout.

    Returns:
        tuple:
            c_vec (torch.Tensor): Combined pooled CLIP representation
                with shape (B, P_l + P_g).
            c_ctxt (torch.Tensor): Combined text context with shape
                (B, 2L, W_t5).
    """
    # Validate the caption dropout probability.
    if not 0.0 <= drop_p <= 1.0:
        raise ValueError("drop_p must be between 0.0 and 1.0.")

    # Unpack the three frozen text encoders.
    clip_l, clip_g, t5 = encoders

    # Run all three encoders on the input tokens.
    # Each CLIP encoder returns (pooled_output, hidden_states).
    pooled_l, hidden_l = clip_l(tokens)
    pooled_g, hidden_g = clip_g(tokens)

    # T5 returns its final hidden states.
    hidden_t5 = t5(tokens)

    # Apply independent caption dropout to each encoder.
    # Exactly one random tensor of shape (B, 3) is drawn when
    # dropout is enabled.
    if drop_p > 0.0:
        keep = torch.rand(
            tokens.shape[0],
            3,
            generator=generator
        ) >= drop_p

        # Drop the pooled and token representations of CLIP-L.
        mask = keep[:, 0].to(
            device=pooled_l.device,
            dtype=pooled_l.dtype
        )
        pooled_l = pooled_l * mask.unsqueeze(-1)

        mask = keep[:, 0].to(
            device=hidden_l.device,
            dtype=hidden_l.dtype
        )
        hidden_l = hidden_l * mask.view(-1, 1, 1)

        # Drop the pooled and token representations of CLIP-G.
        mask = keep[:, 1].to(
            device=pooled_g.device,
            dtype=pooled_g.dtype
        )
        pooled_g = pooled_g * mask.unsqueeze(-1)

        mask = keep[:, 1].to(
            device=hidden_g.device,
            dtype=hidden_g.dtype
        )
        hidden_g = hidden_g * mask.view(-1, 1, 1)

        # Drop the T5 token representations.
        mask = keep[:, 2].to(
            device=hidden_t5.device,
            dtype=hidden_t5.dtype
        )
        hidden_t5 = hidden_t5 * mask.view(-1, 1, 1)

    # ---------------------------------------------------------
    # 1. Construct the pooled conditioning vector.
    # ---------------------------------------------------------
    # Concatenate the two pooled CLIP representations.
    # CLIP-L comes first, followed by CLIP-G.
    c_vec = torch.cat(
        [pooled_l, pooled_g],
        dim=-1
    )

    # ---------------------------------------------------------
    # 2. Construct the CLIP token representation.
    # ---------------------------------------------------------
    # Concatenate CLIP-L and CLIP-G hidden states along
    # the feature dimension, keeping CLIP-L first.
    clip_hidden = torch.cat(
        [hidden_l, hidden_g],
        dim=-1
    )

    # Determine how much right-padding is required to match
    # the hidden dimension of T5.
    t5_width = hidden_t5.shape[-1]
    clip_width = clip_hidden.shape[-1]

    pad_width = t5_width - clip_width

    if pad_width < 0:
        raise ValueError(
            "Combined CLIP hidden dimension cannot exceed "
            "the T5 hidden dimension."
        )

    # Zero-pad the CLIP representation on the right.
    if pad_width > 0:
        padding = clip_hidden.new_zeros(
            (*clip_hidden.shape[:-1], pad_width)
        )

        clip_hidden = torch.cat(
            [clip_hidden, padding],
            dim=-1
        )

    # ---------------------------------------------------------
    # 3. Combine CLIP and T5 token sequences.
    # ---------------------------------------------------------
    # Place CLIP tokens first, followed by T5 tokens.
    # Both representations now have the same hidden dimension.
    c_ctxt = torch.cat(
        [clip_hidden, hidden_t5],
        dim=1
    )

    return c_vec, c_ctxt

# Step 7 - patchify
def patchify(x, p=2):
    """
    Convert an image tensor into a sequence of non-overlapping patches.

    Input:
        x: Tensor of shape (B, C, H, W).

    Output:
        Tensor of shape (B, (H/p)*(W/p), p*p*C).

    Patches are arranged in row-major order:
        patch position = patch_row * (W/p) + patch_col.

    Within each patch, values are flattened in the order:
        pixel row -> pixel column -> channel.

    Args:
        x (torch.Tensor): Input image tensor.
        p (int): Patch size.

    Returns:
        torch.Tensor: Flattened image patches.
    """
    # Validate the input dimensions.
    if x.ndim != 4:
        raise ValueError(
            "Input must have shape (B, C, H, W)."
        )

    if p <= 0:
        raise ValueError("Patch size p must be positive.")

    B, C, H, W = x.shape

    # Ensure that the image dimensions are divisible by the patch size.
    if H % p != 0 or W % p != 0:
        raise ValueError(
            "Image height and width must be divisible by patch size."
        )

    # Calculate the number of patches along each spatial dimension.
    H_p = H // p
    W_p = W // p

    # Split the image into individual patch dimensions.
    # Shape: (B, C, H_p, p, W_p, p)
    x = x.reshape(B, C, H_p, p, W_p, p)

    # Rearrange dimensions to obtain:
    # (B, H_p, W_p, p, p, C)
    #
    # This ensures row-major patch ordering and pixel values
    # ordered as row, column, channel within each patch.
    x = x.permute(0, 2, 4, 3, 5, 1).contiguous()

    # Flatten the patch grid and the individual patch contents.
    # Final shape: (B, H_p * W_p, p * p * C)
    seq = x.reshape(B, H_p * W_p, p * p * C)

    return seq


def unpatchify(seq, C, H, W, p=2):
    """
    Reconstruct an image tensor from a sequence of patches.

    Input:
        seq: Tensor of shape (B, (H/p)*(W/p), p*p*C).

    Output:
        Tensor of shape (B, C, H, W).

    This function reverses the exact dimension rearrangement
    performed by patchify().

    Args:
        seq (torch.Tensor): Flattened image patches.
        C (int): Number of image channels.
        H (int): Original image height.
        W (int): Original image width.
        p (int): Patch size.

    Returns:
        torch.Tensor: Reconstructed image tensor.
    """
    # Validate the input dimensions.
    if seq.ndim != 3:
        raise ValueError(
            "Input sequence must have shape (B, N, patch_dim)."
        )

    if p <= 0:
        raise ValueError("Patch size p must be positive.")

    # Ensure that the original image dimensions are compatible
    # with the specified patch size.
    if H % p != 0 or W % p != 0:
        raise ValueError(
            "Image height and width must be divisible by patch size."
        )

    B, N, patch_dim = seq.shape

    # Calculate the expected number of patches and patch dimension.
    H_p = H // p
    W_p = W // p

    expected_N = H_p * W_p
    expected_patch_dim = p * p * C

    # Verify that the sequence dimensions match the requested image.
    if N != expected_N:
        raise ValueError(
            f"Expected {expected_N} patches, but received {N}."
        )

    if patch_dim != expected_patch_dim:
        raise ValueError(
            f"Expected patch dimension {expected_patch_dim}, "
            f"but received {patch_dim}."
        )

    # Restore the individual patch dimensions.
    # Shape: (B, H_p, W_p, p, p, C)
    x = seq.reshape(B, H_p, W_p, p, p, C)

    # Reverse the permutation performed by patchify():
    # (B, H_p, W_p, p, p, C)
    #          ->
    # (B, C, H_p, p, W_p, p)
    x = x.permute(0, 5, 1, 3, 2, 4).contiguous()

    # Merge the patch-grid dimensions and within-patch dimensions.
    # Final shape: (B, C, H, W)
    x = x.reshape(B, C, H, W)

    return x

# Step 8 - joint_attention
def joint_attention(q_c, k_c, v_c, q_x, k_x, v_x):
    """
    Perform joint scaled dot-product attention over text and image tokens.

    Text tensors:
        q_c, k_c, v_c: (B, heads, L_c, d)

    Image tensors:
        q_x, k_x, v_x: (B, heads, L_x, d)

    Text tokens are concatenated before image tokens along the
    sequence dimension. Both streams participate in the same
    attention operation.

    Args:
        q_c, k_c, v_c (torch.Tensor): Text queries, keys, and values.
        q_x, k_x, v_x (torch.Tensor): Image queries, keys, and values.

    Returns:
        tuple:
            o_c: Text attention output, shape (B, heads, L_c, d).
            o_x: Image attention output, shape (B, heads, L_x, d).
            logits: Attention logits, shape
                    (B, heads, L_c + L_x, L_c + L_x).
    """
    # Record the number of text tokens.
    L_c = q_c.shape[-2]

    # Determine the head dimension for attention scaling.
    d = q_c.shape[-1]

    # ---------------------------------------------------------
    # 1. Construct the joint query, key, and value sequences.
    # ---------------------------------------------------------
    # Concatenate text tokens first and image tokens second.
    # The sequence dimension is -2.
    q = torch.cat([q_c, q_x], dim=-2)
    k = torch.cat([k_c, k_x], dim=-2)
    v = torch.cat([v_c, v_x], dim=-2)

    # ---------------------------------------------------------
    # 2. Calculate scaled dot-product attention logits.
    # ---------------------------------------------------------
    # logits = QK^T / sqrt(d)
    #
    # Transpose the final two dimensions of K to calculate
    # pairwise similarities between all joint tokens.
    logits = torch.matmul(
        q,
        k.transpose(-2, -1)
    ) * (d ** -0.5)

    # ---------------------------------------------------------
    # 3. Compute attention weights.
    # ---------------------------------------------------------
    # Every text and image token can attend to every other token.
    # No attention mask is applied.
    attention_weights = torch.softmax(logits, dim=-1)

    # ---------------------------------------------------------
    # 4. Compute joint attention output.
    # ---------------------------------------------------------
    output = torch.matmul(attention_weights, v)

    # ---------------------------------------------------------
    # 5. Separate text and image attention outputs.
    # ---------------------------------------------------------
    # The first L_c positions correspond to text tokens.
    # The remaining positions correspond to image tokens.
    o_c = output[..., :L_c, :]
    o_x = output[..., L_c:, :]

    return o_c, o_x, logits

# Step 9 - RMSNorm
class RMSNorm(nn.Module):
    """
    Root Mean Square Normalization with a learnable scale.

    Normalizes the input over its last dimension:

        RMSNorm(x) = x / sqrt(mean(x^2) + eps) * weight

    No mean subtraction or bias is applied.

    Args:
        dim (int): Size of the last input dimension.
        eps (float): Small numerical stability constant.
    """

    def __init__(self, dim, eps=1e-6):
        super().__init__()

        # Store epsilon for numerical stability.
        self.eps = eps

        # Learnable scaling parameter initialized to ones.
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        """
        Apply RMS normalization over the last dimension.

        Args:
            x (torch.Tensor): Input tensor of shape (..., dim).

        Returns:
            torch.Tensor: Normalized tensor with the same shape as x.
        """
        # Calculate the root mean square along the last dimension.
        rms = torch.sqrt(
            x.square().mean(dim=-1, keepdim=True) + self.eps
        )

        # Normalize the input and apply the learnable scale.
        return (x / rms) * self.weight

# Step 10 - MMDiTBlock
import torch.nn.functional as F


class MMDiTBlock(nn.Module):
    """
    One Multimodal Diffusion Transformer (MM-DiT) block.

    Text and image streams maintain separate:
        - Modulation layers
        - QKV projection layers
        - Output projection layers
        - MLP networks
        - Optional query/key RMSNorm layers

    Both streams interact through a single joint-attention operation.

    Conditioning from y modulates both streams using six
    adaptive LayerNorm (adaLN) parameters.

    Args:
        hidden (int): Hidden feature dimension.
        n_heads (int): Number of attention heads.
        qk_norm (bool): Whether to apply RMSNorm to queries and keys.
    """

    def __init__(self, hidden, n_heads, qk_norm=True):
        super().__init__()

        if hidden <= 0 or n_heads <= 0:
            raise ValueError("hidden and n_heads must be positive.")

        if hidden % n_heads != 0:
            raise ValueError(
                "hidden must be divisible by n_heads."
            )

        # Store the transformer configuration.
        self.hidden = hidden
        self.n_heads = n_heads
        self.head_dim = hidden // n_heads
        self.qk_norm = qk_norm

        # -----------------------------------------------------
        # 1. Text stream (c) parameters.
        # -----------------------------------------------------

        # Six modulation vectors:
        # alpha, beta, gamma, delta, epsilon, zeta.
        self.mod_c = nn.Linear(hidden, 6 * hidden)

        # Query, key and value projections.
        self.qkv_c = nn.Linear(hidden, 3 * hidden)

        # Attention output projection.
        self.proj_c = nn.Linear(hidden, hidden)

        # Feed-forward network.
        self.mlp_c = nn.Sequential(
            nn.Linear(hidden, 4 * hidden),
            nn.GELU(),
            nn.Linear(4 * hidden, hidden)
        )

        # -----------------------------------------------------
        # 2. Image stream (x) parameters.
        # -----------------------------------------------------

        # Independent modulation parameters for image tokens.
        self.mod_x = nn.Linear(hidden, 6 * hidden)

        # Independent query, key and value projections.
        self.qkv_x = nn.Linear(hidden, 3 * hidden)

        # Independent attention output projection.
        self.proj_x = nn.Linear(hidden, hidden)

        # Independent feed-forward network.
        self.mlp_x = nn.Sequential(
            nn.Linear(hidden, 4 * hidden),
            nn.GELU(),
            nn.Linear(4 * hidden, hidden)
        )

        # -----------------------------------------------------
        # 3. Optional query/key RMS normalization.
        # -----------------------------------------------------

        if self.qk_norm:
            # Text stream query and key normalization.
            self.q_norm_c = RMSNorm(self.head_dim)
            self.k_norm_c = RMSNorm(self.head_dim)

            # Image stream query and key normalization.
            self.q_norm_x = RMSNorm(self.head_dim)
            self.k_norm_x = RMSNorm(self.head_dim)

        # Store the most recent attention logits for inspection.
        self.last_logits = None

    def forward(self, c, x, y):
        """
        Process text and image streams through one MM-DiT block.

        Args:
            c (torch.Tensor): Text tokens, shape (B, L_c, hidden).
            x (torch.Tensor): Image tokens, shape (B, L_x, hidden).
            y (torch.Tensor): Conditioning vector, shape (B, hidden).

        Returns:
            tuple:
                Updated text tokens with shape (B, L_c, hidden).
                Updated image tokens with shape (B, L_x, hidden).
        """

        # Validate input dimensions.
        if c.ndim != 3 or x.ndim != 3 or y.ndim != 2:
            raise ValueError(
                "Expected c and x with shape (B, L, hidden) "
                "and y with shape (B, hidden)."
            )

        if c.shape[0] != x.shape[0] or c.shape[0] != y.shape[0]:
            raise ValueError("Batch dimensions must match.")

        if (
            c.shape[-1] != self.hidden
            or x.shape[-1] != self.hidden
            or y.shape[-1] != self.hidden
        ):
            raise ValueError(
                "All feature dimensions must equal hidden."
            )

        # Apply SiLU to the conditioning vector.
        y = F.silu(y)

        # =====================================================
        # 1. Text stream: modulation and QKV projections.
        # =====================================================

        # Generate six adaptive modulation vectors.
        alpha_c, beta_c, gamma_c, delta_c, epsilon_c, zeta_c = (
            self.mod_c(y)[:, None].chunk(6, dim=-1)
        )

        # Apply non-affine LayerNorm followed by modulation.
        h_c = (
            alpha_c * F.layer_norm(c, (self.hidden,))
            + beta_c
        )

        # Project text features into queries, keys and values.
        q_c, k_c, v_c = self.qkv_c(h_c).chunk(3, dim=-1)

        # Reshape into multi-head attention format:
        # (B, L_c, hidden) -> (B, heads, L_c, head_dim).
        B, L_c, _ = q_c.shape

        q_c = q_c.reshape(
            B, L_c, self.n_heads, self.head_dim
        ).transpose(1, 2)

        k_c = k_c.reshape(
            B, L_c, self.n_heads, self.head_dim
        ).transpose(1, 2)

        v_c = v_c.reshape(
            B, L_c, self.n_heads, self.head_dim
        ).transpose(1, 2)

        # Apply RMSNorm to text queries and keys when enabled.
        if self.qk_norm:
            q_c = self.q_norm_c(q_c)
            k_c = self.k_norm_c(k_c)

        # =====================================================
        # 2. Image stream: modulation and QKV projections.
        # =====================================================

        # Generate six independent image modulation vectors.
        alpha_x, beta_x, gamma_x, delta_x, epsilon_x, zeta_x = (
            self.mod_x(y)[:, None].chunk(6, dim=-1)
        )

        # Apply non-affine LayerNorm followed by modulation.
        h_x = (
            alpha_x * F.layer_norm(x, (self.hidden,))
            + beta_x
        )

        # Project image features into queries, keys and values.
        q_x, k_x, v_x = self.qkv_x(h_x).chunk(3, dim=-1)

        # Reshape into multi-head attention format.
        B, L_x, _ = q_x.shape

        q_x = q_x.reshape(
            B, L_x, self.n_heads, self.head_dim
        ).transpose(1, 2)

        k_x = k_x.reshape(
            B, L_x, self.n_heads, self.head_dim
        ).transpose(1, 2)

        v_x = v_x.reshape(
            B, L_x, self.n_heads, self.head_dim
        ).transpose(1, 2)

        # Apply RMSNorm to image queries and keys when enabled.
        if self.qk_norm:
            q_x = self.q_norm_x(q_x)
            k_x = self.k_norm_x(k_x)

        # =====================================================
        # 3. Single joint text-image attention.
        # =====================================================

        # Both streams interact through the same attention operation.
        # Text tokens are placed before image tokens.
        o_c, o_x, logits = joint_attention(
            q_c, k_c, v_c,
            q_x, k_x, v_x
        )

        # Save detached attention logits for diagnostics.
        self.last_logits = logits.detach()

        # =====================================================
        # 4. Text stream: attention and MLP residual updates.
        # =====================================================

        # Restore the text attention output to (B, L_c, hidden).
        o_c = o_c.transpose(1, 2).reshape(
            B, L_c, self.hidden
        )

        # Attention residual connection with adaptive gating.
        c = c + gamma_c * self.proj_c(o_c)

        # MLP residual connection with adaptive modulation.
        c = c + zeta_c * self.mlp_c(
            delta_c * F.layer_norm(c, (self.hidden,))
            + epsilon_c
        )

        # =====================================================
        # 5. Image stream: attention and MLP residual updates.
        # =====================================================

        # Restore the image attention output to (B, L_x, hidden).
        o_x = o_x.transpose(1, 2).reshape(
            B, L_x, self.hidden
        )

        # Attention residual connection with adaptive gating.
        x = x + gamma_x * self.proj_x(o_x)

        # MLP residual connection with adaptive modulation.
        x = x + zeta_x * self.mlp_x(
            delta_x * F.layer_norm(x, (self.hidden,))
            + epsilon_x
        )

        return c, x

# Step 11 - MMDiT
class MMDiT(nn.Module):
    """
    Complete Multimodal Diffusion Transformer (MM-DiT).

    The network:
        1. Converts image latents into patches and embeds them.
        2. Embeds text context tokens.
        3. Combines timestep and pooled text conditioning.
        4. Processes both streams through MM-DiT blocks.
        5. Applies final adaptive modulation to image tokens.
        6. Reconstructs the predicted image from patches.

    Args:
        in_ch (int): Number of input image channels.
        size (int): Spatial image resolution (height and width).
        patch (int): Patch size.
        hidden (int): Transformer hidden dimension.
        depth (int): Number of MM-DiT blocks.
        n_heads (int): Number of attention heads.
        ctx_dim (int): Text context embedding dimension.
        vec_dim (int): Pooled text conditioning dimension.
        qk_norm (bool): Whether to use QK-RMSNorm.
    """

    def __init__(
        self,
        in_ch=1,
        size=8,
        patch=2,
        hidden=48,
        depth=2,
        n_heads=2,
        ctx_dim=64,
        vec_dim=48,
        qk_norm=True
    ):
        super().__init__()

        # Store the main network configuration.
        self.in_ch = in_ch
        self.size = size
        self.patch = patch
        self.hidden = hidden

        # Validate the image and patch configuration.
        if patch <= 0 or size <= 0 or size % patch != 0:
            raise ValueError(
                "size must be positive and divisible by patch."
            )

        # -----------------------------------------------------
        # 1. Image patch embedding.
        # -----------------------------------------------------
        # Each patch contains patch * patch * in_ch values.
        # Project each flattened patch into the hidden dimension.
        self.x_embed = nn.Linear(
            patch * patch * in_ch,
            hidden
        )

        # Learnable positional embeddings for image patches.
        num_patches = (size // patch) ** 2

        self.pos = nn.Parameter(
            0.02 * torch.randn(1, num_patches, hidden)
        )

        # -----------------------------------------------------
        # 2. Text context embedding.
        # -----------------------------------------------------
        # Project the combined CLIP and T5 token representations
        # into the transformer hidden dimension.
        self.c_embed = nn.Linear(
            ctx_dim,
            hidden
        )

        # -----------------------------------------------------
        # 3. Timestep conditioning MLP.
        # -----------------------------------------------------
        # Converts timestep embeddings into hidden-dimensional
        # conditioning vectors.
        self.t_mlp = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden)
        )

        # -----------------------------------------------------
        # 4. Pooled text conditioning MLP.
        # -----------------------------------------------------
        # Projects the concatenated pooled CLIP representation
        # into the transformer hidden dimension.
        self.vec_mlp = nn.Sequential(
            nn.Linear(vec_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden)
        )

        # -----------------------------------------------------
        # 5. Stack of MM-DiT blocks.
        # -----------------------------------------------------
        # Every block maintains separate text and image weights
        # while using a shared joint-attention operation.
        self.blocks = nn.ModuleList([
            MMDiTBlock(hidden, n_heads, qk_norm)
            for _ in range(depth)
        ])

        # -----------------------------------------------------
        # 6. Final adaptive modulation layer.
        # -----------------------------------------------------
        # Produces two conditioning vectors:
        # alpha (scale) and beta (shift).
        self.final_mod = nn.Linear(
            hidden,
            2 * hidden
        )

        # Project each image token back to its flattened
        # patch representation.
        self.final = nn.Linear(
            hidden,
            patch * patch * in_ch
        )

    def forward(self, z, t, c_vec, c_ctxt):
        """
        Forward pass through the complete MM-DiT network.

        Args:
            z (torch.Tensor): Noisy image latent,
                shape (B, in_ch, size, size).

            t (torch.Tensor): Timesteps,
                shape (B,).

            c_vec (torch.Tensor): Pooled text conditioning,
                shape (B, vec_dim).

            c_ctxt (torch.Tensor): Text context tokens,
                shape (B, L, ctx_dim).

        Returns:
            torch.Tensor: Predicted image tensor with shape
                (B, in_ch, size, size).
        """

        # -----------------------------------------------------
        # 1. Construct the combined conditioning vector.
        # -----------------------------------------------------
        # Embed the timestep using the existing timestep_embedding
        # function from the project.
        t_emb = timestep_embedding(t, self.hidden)

        # Combine timestep conditioning and pooled text conditioning.
        y = (
            self.t_mlp(t_emb)
            + self.vec_mlp(c_vec)
        )

        # -----------------------------------------------------
        # 2. Embed image and text tokens.
        # -----------------------------------------------------
        # Convert the noisy image into flattened patches,
        # project them into the hidden dimension, and add
        # learnable positional embeddings.
        x = (
            self.x_embed(patchify(z, self.patch))
            + self.pos
        )

        # Project text context tokens into the hidden dimension.
        c = self.c_embed(c_ctxt)

        # -----------------------------------------------------
        # 3. Process both streams through MM-DiT blocks.
        # -----------------------------------------------------
        # Text and image tokens interact through joint attention
        # in every transformer block.
        for block in self.blocks:
            c, x = block(c, x, y)

        # -----------------------------------------------------
        # 4. Apply final adaptive modulation.
        # -----------------------------------------------------
        # Generate the final scale and shift vectors.
        alpha, beta = (
            self.final_mod(F.silu(y))[:, None]
            .chunk(2, dim=-1)
        )

        # Normalize and modulate the image token representations.
        x = F.layer_norm(
            x,
            (self.hidden,)
        )

        x = alpha * x + beta

        # -----------------------------------------------------
        # 5. Project image tokens back into patch space.
        # -----------------------------------------------------
        x = self.final(x)

        # -----------------------------------------------------
        # 6. Reconstruct the predicted image.
        # -----------------------------------------------------
        # The final text stream representation is not needed.
        return unpatchify(
            x,
            self.in_ch,
            self.size,
            self.size,
            self.patch
        )

# Step 12 - train_flow
def train_flow(
    model,
    images,
    labels,
    encoders,
    steps,
    form="rf",
    sampler="uniform",
    m=0.0,
    s=1.0,
    alpha=1.0,
    batch_size=32,
    lr=3e-3,
    drop_p=0.464,
    seed=0
):
    """
    Train an MM-DiT model using the unified flow formulation loss.

    Each training step performs the following operations:

        1. Sample image indices.
        2. Generate caption tokens.
        3. Compute text conditioning with caption dropout.
        4. Sample and shift timesteps.
        5. Generate Gaussian noise.
        6. Construct the noisy interpolation path.
        7. Compute the formulation-specific loss.
        8. Update model parameters using AdamW.

    Args:
        model (nn.Module): MM-DiT network.
        images (torch.Tensor): Training images.
        labels: Corresponding image labels or captions.
        encoders (tuple): Frozen text encoders.
        steps (int): Number of optimization steps.
        form (str): Prediction formulation ("rf", "eps/cos", or "v/cos").
        sampler (str): Timestep sampling strategy.
        m (float): Logit-normal location parameter.
        s (float): Sampling scale parameter.
        alpha (float): Resolution-dependent timestep shift.
        batch_size (int): Number of training samples per step.
        lr (float): AdamW learning rate.
        drop_p (float): Caption dropout probability.
        seed (int): Random seed.

    Returns:
        list: Training losses as Python floating-point numbers.
    """

    # Create a reproducible random number generator.
    g = torch.Generator().manual_seed(seed)

    # Initialize the AdamW optimizer with PyTorch default settings.
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=lr
    )

    # Enable training mode for the model.
    model.train()

    # Store the loss from every optimization step.
    losses = []

    # Select the appropriate interpolation path.
    kind = "rf" if form == "rf" else "cos"

    # ---------------------------------------------------------
    # Generate caption tokens locally.
    # This avoids depending on caption_tokens() in scaffold.py.
    # ---------------------------------------------------------
    number_words = [
        "zero", "one", "two", "three", "four",
        "five", "six", "seven", "eight", "nine"
    ]

    templates = [
        "a {}", "the digit {}", "a handwritten {}",
        "the handwritten digit {}", "number {}"
    ]

    vocab = [
        "<pad>", "a", "an", "the", "digit",
        "handwritten", "number"
    ] + number_words

    def make_caption_tokens(batch_labels):
        template_ids = torch.randint(
            len(templates),
            (len(batch_labels),),
            generator=g
        )

        texts = []

        for label, template_id in zip(batch_labels, template_ids):
            text = templates[int(template_id)].format(
                number_words[int(label)]
            )

            texts.append(text.replace("a eight", "an eight"))

        tokens = torch.zeros(
            len(texts),
            4,
            dtype=torch.long
        )

        for i, text in enumerate(texts):
            words = text.split()[:4]

            tokens[i, :len(words)] = torch.tensor(
                [vocab.index(word) for word in words]
            )

        return tokens

    # ---------------------------------------------------------
    # Training loop.
    # ---------------------------------------------------------
    for _ in range(steps):

        # 1. Sample image indices and retrieve the corresponding
        #    clean training images.
        idx = torch.randint(
            len(images),
            (batch_size,),
            generator=g
        )

        x0 = images[idx]

        # 2. Generate caption tokens for the selected images.
        tokens = make_caption_tokens(labels[idx])

        # 3. Compute text conditioning.
        #    The three frozen text encoders are evaluated without
        #    constructing gradients, while caption dropout remains
        #    controlled by the shared random generator.
        with torch.no_grad():
            c_vec, c_ctxt = text_conditioning(
                tokens,
                encoders,
                drop_p,
                g
            )

        # 4. Sample training timesteps and apply the resolution-
        #    dependent timestep shift.
        t = sample_timesteps(
            batch_size,
            sampler,
            g,
            m,
            s
        )

        t = shift_timesteps(t, alpha)

        # 5. Generate Gaussian noise with the same shape as x0.
        eps = torch.randn(
            x0.shape,
            generator=g
        )

        # -----------------------------------------------------
        # Construct the noisy interpolation path.
        # -----------------------------------------------------
        # z_t = a_t * x0 + b_t * eps
        #
        # The coefficient schedule depends on the formulation:
        # Rectified Flow uses the straight-line path, while the
        # other formulations use the cosine path.

        a, b, _, _ = path_coefficients(
            t,
            kind=kind
        )

        # Broadcast the per-sample coefficients across the
        # image dimensions.
        z = (
            bcast(a, x0) * x0
            + bcast(b, x0) * eps
        )

        # -----------------------------------------------------
        # Compute the unified formulation loss.
        # -----------------------------------------------------
        # The network output is converted internally into an
        # equivalent noise prediction by formulation_loss().
        out = model(z, t, c_vec, c_ctxt)

        loss = formulation_loss(
            out,
            z,
            eps,
            t,
            form
        )

        # -----------------------------------------------------
        # Optimize the model parameters.
        # -----------------------------------------------------
        opt.zero_grad()

        loss.backward()

        opt.step()

        # Store the loss as a standard Python float.
        losses.append(loss.item())

    return losses

# Step 13 - euler_sample
def velocity_from_output(out, z, t, form):
    """
    Convert a network prediction into the velocity dz/dt
    of the corresponding interpolation path.

    Supported formulations:
        - "rf":      Direct velocity prediction.
        - "v/cos":   Cosine path with velocity prediction.
        - "eps/cos": Cosine path with noise prediction.

    Args:
        out (torch.Tensor): Network output, shape (B, ...).
        z (torch.Tensor): Current noisy state, shape (B, ...).
        t (torch.Tensor): Current timesteps, shape (B,).
        form (str): Prediction formulation.

    Returns:
        torch.Tensor: Velocity dz/dt with the same shape as z.
    """
    # Validate the prediction formulation.
    if form not in ("rf", "v/cos", "eps/cos"):
        raise ValueError(
            f"Unsupported formulation: {form!r}. "
            "Expected 'rf', 'v/cos', or 'eps/cos'."
        )

    # Rectified Flow directly predicts the velocity.
    if form == "rf":
        return out

    # The remaining formulations use the cosine interpolation path.
    a, b, da, db = path_coefficients(t, kind="cos")

    # Broadcast scalar coefficients across all non-batch dimensions.
    a = bcast(a, z)
    b = bcast(b, z)
    da = bcast(da, z)
    db = bcast(db, z)

    # ---------------------------------------------------------
    # Cosine path with v-prediction.
    # ---------------------------------------------------------
    if form == "v/cos":
        # Recover the clean data prediction:
        # x0_hat = a * z - b * v_theta
        x0_hat = a * z - b * out

        # Recover the Gaussian noise prediction:
        # eps_hat = a * v_theta + b * z
        eps_hat = a * out + b * z

    # ---------------------------------------------------------
    # Cosine path with noise prediction.
    # ---------------------------------------------------------
    else:  # form == "eps/cos"

        # The network directly predicts Gaussian noise.
        eps_hat = out

        # Recover the clean data prediction:
        # x0_hat = (z - b * eps_hat) / a
        x0_hat = (z - b * eps_hat) / a

    # ---------------------------------------------------------
    # Calculate the velocity of the interpolation path.
    # ---------------------------------------------------------
    # dz/dt = da/dt * x0_hat + db/dt * eps_hat
    velocity = da * x0_hat + db * eps_hat

    return velocity


def euler_sample(
    out_fn,
    noise,
    n_steps,
    form="rf",
    alpha=1.0,
    t_max=1.0
):
    """
    Generate samples using reverse-time Euler integration.

    Integration proceeds from noise at t_max towards data at t=0.

    The sampling grid is constructed as:

        ts = shift_timesteps(
            torch.linspace(t_max, 0, n_steps + 1),
            alpha
        )

    At every step:
        1. Evaluate the network.
        2. Convert its output into path velocity.
        3. Perform an Euler update.
        4. Accumulate the per-sample path length.

    Args:
        out_fn (callable): Function taking (z, t) and returning
            the network prediction.
        noise (torch.Tensor): Initial Gaussian noise with shape (B, ...).
        n_steps (int): Number of Euler integration steps.
        form (str): Prediction formulation.
        alpha (float): Resolution-dependent timestep shift.
        t_max (float): Initial integration time.

    Returns:
        tuple:
            z (torch.Tensor): Generated samples.
            path_length (torch.Tensor): Total path length for each
                sample, with shape (B,).
    """
    # Validate the prediction formulation.
    if form not in ("rf", "v/cos", "eps/cos"):
        raise ValueError(
            f"Unsupported formulation: {form!r}. "
            "Expected 'rf', 'v/cos', or 'eps/cos'."
        )

    # Validate the number of Euler integration steps.
    if n_steps <= 0:
        raise ValueError("n_steps must be positive.")

    # The noise tensor must contain a batch dimension.
    if noise.ndim < 2:
        raise ValueError(
            "noise must have a batch dimension and at least one "
            "feature dimension."
        )

    # ---------------------------------------------------------
    # 1. Construct the shifted reverse-time sampling grid.
    # ---------------------------------------------------------
    ts = torch.linspace(
        t_max,
        0.0,
        n_steps + 1,
        device=noise.device,
        dtype=noise.dtype
    )

    ts = shift_timesteps(ts, alpha)

    # Initialize the current state with the supplied Gaussian noise.
    # Clone to avoid modifying the original noise tensor.
    z = noise.clone()

    # Initialize one accumulated path length per batch sample.
    path_length = torch.zeros(
        noise.shape[0],
        device=noise.device,
        dtype=noise.dtype
    )

    # ---------------------------------------------------------
    # 2. Perform reverse-time Euler integration.
    # ---------------------------------------------------------
    for i in range(n_steps):

        # Construct the batch of current timesteps.
        # Shape: (B,)
        t = ts[i].expand(noise.shape[0])

        # Calculate the negative Euler time increment.
        dt = ts[i + 1] - ts[i]

        # Evaluate the network and convert its output into velocity.
        velocity = velocity_from_output(
            out_fn(z, t),
            z,
            t,
            form
        )

        # Calculate the displacement for this Euler step.
        displacement = dt * velocity

        # Euler update:
        # z_(t + dt) = z_t + dt * velocity
        z = z + displacement

        # Calculate the Euclidean norm of each sample's
        # complete displacement, flattening all non-batch dimensions.
        step_length = torch.linalg.vector_norm(
            displacement.reshape(displacement.shape[0], -1),
            ord=2,
            dim=1
        )

        # Accumulate the sampling path length.
        path_length = path_length + step_length

    return z, path_length

# Step 14 - nondominated_rank
def nondominated_rank(clip, fid):
    """
    Perform non-dominated sorting using two evaluation metrics.

    Objectives:
        - Maximize CLIP score.
        - Minimize FID.

    A formulation j dominates formulation i when:

        clip[j] >= clip[i]
        fid[j] <= fid[i]

    and at least one inequality is strict.

    The algorithm repeatedly identifies the non-dominated
    formulations, assigns them the current front number, and
    removes them before processing the next front.

    Formulations with identical scores do not dominate each other
    and therefore belong to the same Pareto front.

    Args:
        clip (list): CLIP scores, where higher is better.
        fid (list): FID scores, where lower is better.

    Returns:
        list: Non-dominated rank of each formulation.
              Rank 1 represents the best Pareto front.
    """
    # Both metric lists must contain the same number of entries.
    if len(clip) != len(fid):
        raise ValueError(
            "CLIP and FID lists must have the same length."
        )

    n = len(clip)

    # Initialize the rank of every formulation.
    ranks = [0] * n

    # Initially, all formulations are unranked.
    remaining = list(range(n))

    # Pareto front numbering starts at 1.
    current_rank = 1

    # Continue until every formulation has been assigned a rank.
    while remaining:

        # Store the indices belonging to the current Pareto front.
        front = []

        # Examine every formulation that has not yet been ranked.
        for i in remaining:

            dominated = False

            # Check whether another unranked formulation
            # dominates the current formulation.
            for j in remaining:

                if i == j:
                    continue

                # Formulation j dominates formulation i when
                # it is no worse in both objectives and strictly
                # better in at least one objective.
                if (
                    clip[j] >= clip[i]
                    and fid[j] <= fid[i]
                    and (
                        clip[j] > clip[i]
                        or fid[j] < fid[i]
                    )
                ):
                    dominated = True
                    break

            # A formulation is part of the current front if
            # no other unranked formulation dominates it.
            if not dominated:
                front.append(i)

        # Assign the current rank to every member of this front.
        for i in front:
            ranks[i] = current_rank

        # Remove the current front from the unranked formulations.
        front_indices = set(front)

        remaining = [
            i for i in remaining
            if i not in front_indices
        ]

        # Move to the next Pareto front.
        current_rank += 1

    return ranks

