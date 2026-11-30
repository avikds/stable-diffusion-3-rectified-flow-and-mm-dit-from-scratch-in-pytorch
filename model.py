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

