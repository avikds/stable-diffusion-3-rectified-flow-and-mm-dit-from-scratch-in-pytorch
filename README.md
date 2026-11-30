# Stable Diffusion 3: Rectified Flow and MM-DiT from Scratch in PyTorch

Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (Esser et al., Stability AI, 2024, the Stable Diffusion 3 paper), rebuilt in PyTorch on one CPU. Write the paper's general flow formulation, z_t = a_t x_0 + b_t eps with noise at t = 1, and the one weighted noise-prediction loss that covers rectified flow, noise prediction and v-prediction; the timestep samplers it compares (logit-normal, mode with heavy tails, CosMap) and the resolution-dependent timestep shift; then the MM-DiT: three frozen text encoders combined as the paper combines them, with caption dropout, 2 x 2 patches, one joint attention over text and image tokens with separate weights for each, modulation from the timestep and the pooled text, and RMSNorm on queries and keys. The final script trains the same MM-DiT on captioned 8 x 8 digits ('the digit seven') under six formulations, scores Euler samples with a caption-agreement score and a Frechet distance, ranks them by non-dominated sorting as the paper does, and then tests caption dropout, QK-normalisation at a learning rate that makes attention logits grow, and the timestep shift. Our numbers are printed next to the paper's, with every place the small run differs stated plainly.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** path_coefficients
- [x] **2.** eps_from_output
- [x] **3.** formulation_loss
- [x] **4.** sample_timesteps
- [x] **5.** shift_timesteps
- [x] **6.** text_conditioning
- [x] **7.** patchify
- [x] **8.** joint_attention
- [x] **9.** RMSNorm
- [x] **10.** MMDiTBlock
- [x] **11.** MMDiT
- [x] **12.** train_flow
- [x] **13.** euler_sample
- [x] **14.** nondominated_rank

---

Built on Deep-ML.
