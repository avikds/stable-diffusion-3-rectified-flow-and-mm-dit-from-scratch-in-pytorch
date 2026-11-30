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

## Results

```
C:\Users\avikd\AppData\Roaming\Python\Python314\site-packages\triton\windows_utils.py:465: UserWarning: Failed to find CUDA. Install CUDA Toolkit (https://developer.nvidia.com/cuda-downloads) or set CUDA_HOME / CUDA_PATH environment variable.
  warnings.warn("Failed to find CUDA."
Data: 1,500 training and 297 test digits, 8 x 8, normalised with mean 0.305 and std 0.375.
Captions: 5 templates per digit ('the digit seven', 'a handwritten eight', ...), 3 frozen random text encoders.
Judge (stand-in for CLIP and Inception features): test accuracy 92.3%; real test digits get
caption score 0.913 and Frechet distance 7.60 to the training digits.

[1] One weighted noise-prediction loss: the factor -1/2 w_t lambda'_t multiplying ||eps_theta - eps||^2   [4s]
    rf       at t = 0.1, 0.5, 0.9:    1.235    4.000  100.000
    eps/cos  at t = 0.1, 0.5, 0.9:    3.142    3.142    3.142
    v/cos    at t = 0.1, 0.5, 0.9:    1.610    3.142   64.188
    rf: 1 / (1 - t)^2, which is the plain velocity loss ||v - (eps - x0)||^2. eps/cos: the constant pi, the plain
    noise loss. v/cos: pi / (2 cos^2(pi t / 2)), pi / 2 times the plain v loss. Same family, different weights.

[2] Training-time densities (200,000 draws each): share of times per tenth of [0, 1]   [4s]
    uniform             9.9 10.0  9.9  9.9 10.1 10.1 10.0 10.0 10.0 10.0   mean 0.500
    lognorm(0, 1)       1.4  6.7 11.7 14.5 15.7 15.6 14.4 11.6  6.9  1.4   mean 0.500
    lognorm(0.5, 0.6)   0.0  0.1  1.1  5.4 13.7 23.6 27.9 21.1  6.7  0.2   mean 0.613
    mode(1.29)          4.7  5.4  6.8 10.0 23.1 23.0 10.1  6.8  5.5  4.7   mean 0.500
    cosmap              7.0  8.7 10.1 11.7 12.7 12.6 11.7 10.1  8.4  7.1   mean 0.499
    Logit-normal empties the ends and fills the middle; mode keeps some mass at the ends; m > 0 leans to noise.

[3] Six formulations, one MM-DiT (hidden 48, depth 2, 2 heads, QK RMSNorm), 800 AdamW steps of 32, lr 0.003, caption dropout 46.4%   [4s]
  rf                       trained in 22.2s
       5 steps: score 0.874 Frechet 23.05 path  9.36   10 steps: score 0.849 Frechet 22.47 path  9.25   25 steps: score 0.829 Frechet 22.34 path  9.13
  rf/lognorm(0.00, 1.00)   trained in 27.5s
       5 steps: score 0.924 Frechet 13.29 path  9.36   10 steps: score 0.895 Frechet 13.76 path  9.25   25 steps: score 0.872 Frechet 14.09 path  9.15
  rf/mode(1.29)            trained in 18.3s
       5 steps: score 0.933 Frechet 14.31 path  9.30   10 steps: score 0.908 Frechet 14.50 path  9.17   25 steps: score 0.885 Frechet 14.46 path  9.12
  rf/cosmap                trained in 17.1s
       5 steps: score 0.920 Frechet 16.65 path  9.36   10 steps: score 0.887 Frechet 17.02 path  9.25   25 steps: score 0.867 Frechet 17.33 path  9.17
  v/cos                    trained in 17.0s
       5 steps: score 0.864 Frechet 19.83 path 10.30   10 steps: score 0.847 Frechet 18.53 path 10.06   25 steps: score 0.837 Frechet 18.74 path  9.87
  eps/cos                  trained in 19.0s, sampled from t = 0.98
       5 steps: score 0.246 Frechet 71.21 path 15.15   10 steps: score 0.220 Frechet 37.63 path 11.99   25 steps: score 0.181 Frechet 32.95 path 10.33
    187,396 parameters each; score = mean judge probability of the captioned digit
    (higher is better, the CLIP-score stand-in); Frechet = distance of judge features to the test digits (lower is
    better, the FID stand-in); path = mean of the sum of |v dt| over the Euler steps.

    Non-dominated sorting on (score, Frechet), one ranking per number of steps, ranks averaged:
    formulation               5 steps  10 steps  25 steps  average   paper (24 settings)
    rf/lognorm(0.00, 1.00)          1         1         1     1.00   1.54
    rf/mode(1.29)                   1         1         1     1.00   2.75
    rf/cosmap                       2         2         2     2.00   4.13
    v/cos                           3         3         3     3.00   9.17
    rf                              3         3         4     3.33   5.67
    eps/cos                         4         4         5     4.33   not in its ranking
    The paper ranks 61 formulations; among the five listed here its order is rf/lognorm(0, 1), rf/mode(1.29),
    rf/cosmap, rf, v/cos. Of the 10 pairs of these five, 8 are ordered as in the paper here (1 tied, 1 reversed).
    Our ranks come from three settings, one seed and 300 samples: read them as a small rerun.

    rf/lognorm(0.00, 1.00), 25 Euler steps, captions 'the digit zero' ... 'the digit nine':
       +=.      .%*@      %##.      =%+:      =%-      .%+##=     .*:       =@- %     :#*.*     :*#+
      -%@=      :@#@     -#%%:    .#%+#+      #@.      -@#  :     .@        #+- #   ..#*@ -    :*@#@
     .#+.#+     =@*       :*@:       :++      *%.=     -@.. .     #@       .  *+.    .**.#-    -== *
     .%% #=.  ..+@+      . *@:       =#-     =@+ %     =@*%::     @#.-       =#@      #@*:-     *#=@.
     #+  =-     -@%      +.*#         =*:    -%==%+    :+  *     +%+-**.   +..%@*     *..:       :: .
     =*  =:      #%      =*@:       . :##.   .%*@@     .@+ -     *%*%%%     . :*.     @+ .        - .
      =%+@      +@%@      =#@+      =:.%#     *#@+     .:*#-.     +%*+*     :%:..     %--*      -+.@.
       *++      -#*@.    .%*#:     .*@*==     #*@*     :#%         :@#:     -%:       +%#%      -@#*

[4] Validation loss per time level (the four rectified-flow models; all use the same velocity loss)   [125s]
    t:                        0.000  0.143  0.286  0.429  0.571  0.714  0.857  1.000   mean of t < 1
    rf                        69.44  46.27  47.82  52.47  49.35  42.38  33.34  26.67    48.72
    rf/lognorm(0.00, 1.00)    81.19  47.01  47.48  48.87  46.54  39.87  32.17  27.28    49.02
    rf/mode(1.29)             71.00  47.26  48.26  50.17  47.06  40.25  32.30  25.70    48.04
    rf/cosmap                 73.95  45.54  49.11  51.90  49.05  41.67  32.59  26.02    49.12
    As in the paper, the levels are equally spaced and the average leaves out t = 1. The ends are dominated by
    noise no model can predict; logit-normal training trades the ends for the middle.

[5] Caption dropout and using a subset of the text encoders   [126s]
    drop each encoder with p = 0.464: 9.84% of captions lose all three (p^3 = 9.99%)
    drop each encoder with p = 0.463: 9.76% of captions lose all three (p^3 = 9.93%)
    rf/lognorm(0.00, 1.00), all three encoders      : score 0.872  Frechet 14.09
    rf/lognorm(0.00, 1.00), without T5 (zeros)      : score 0.828  Frechet 14.64
    rf/lognorm(0.00, 1.00), T5 only                 : score 0.491  Frechet 24.35
    rf/lognorm(0.00, 1.00), no text (empty prompt)  : score 0.086  Frechet 37.43
    The paper drops T5 at inference to save memory: aesthetics hold (50% win rate), prompt adherence drops a
    little (46%) and typography most (38%). Here every encoder sees the same four words, so each carries the digit.

[6] QK-normalisation: rf/lognorm(0, 1) at a learning rate of 0.03 (300 steps), with and without   [130s]
    qk_norm=False  step 100: max |logit|      3.8, entropy 3.05, loss   65.2
                    step 200: max |logit|    199.6, entropy 1.57, loss   62.7
                    step 300: max |logit|    175.1, entropy 1.58, loss   59.6
    qk_norm=True   step 100: max |logit|      2.9, entropy 3.04, loss   65.3
                    step 200: max |logit|      1.5, entropy 3.06, loss   61.8
                    step 300: max |logit|      1.3, entropy 3.15, loss   58.8
    Attention over 24 tokens has entropy at most log 24 = 3.18. The paper sees logits grow in the last blocks
    of its 2B model when it fine-tunes at high resolution in bf16, and RMSNorm on Q and K stops it. In full
    precision on CPU the same growth needs a learning rate ten times the one used in [3].

[7] The resolution-dependent timestep shift   [137s]
    constant image, n =  64 pixels, t = 0.500: std of the estimate of c 0.1268, formula t / (1 - t) / sqrt(n) = 0.1250
    constant image, n = 256 pixels, t = 0.500: std of the estimate of c 0.0623, formula t / (1 - t) / sqrt(n) = 0.0625
    constant image, n = 256 pixels, t = 0.667: std of the estimate of c 0.1253, formula t / (1 - t) / sqrt(n) = 0.1250
    4 times the pixels at the same t halve the uncertainty; the shift with alpha = sqrt(256 / 64) = 2 restores it.

    Digits copied to 16 x 16 (each pixel 2 x 2), noised at t_m, then averaged back to 8 x 8 and given to the
    8 x 8 model at t_n = shift(t_m, 1 / 2). Error of the model's estimate of x0 (sum of squares per digit):
    t_m = 0.3: t_n = 0.176; 16 x 16 at t_m   1.46   8 x 8 at t_n   1.53   8 x 8 at t_m   4.50
    t_m = 0.5: t_n = 0.333; 16 x 16 at t_m   5.51   8 x 8 at t_n   5.48   8 x 8 at t_m  12.38
    t_m = 0.7: t_n = 0.538; 16 x 16 at t_m  14.16   8 x 8 at t_n  14.20   8 x 8 at t_m  20.47
    t_m = 0.9: t_n = 0.818; 16 x 16 at t_m  23.49   8 x 8 at t_n  23.28   8 x 8 at t_m  24.67
    A 16 x 16 copy at t_m is exactly as noisy as an 8 x 8 digit at the earlier time t_n, the inverse shift.
    Copied pixels are the extreme case of correlated neighbours; the paper uses alpha = 3.0 at 1024 x 1024, and
    its human raters prefer shifts above 1.5 there.

What matches the paper and what does not   [138s]
    Matches: one weighted noise-prediction loss covers rectified flow, noise prediction and v-prediction; text
    conditioning through a joint attention with separate weights per modality learns to draw the captioned digit;
    caption dropout of 46.4% per encoder leaves about 10% of the captions empty and lets the model run without
    T5; QK RMSNorm keeps attention logits bounded when they otherwise grow; the shift formula is exact for
    images whose pixels are copied.
    Read with care: (a) the paper's ranking of formulations comes from 24 settings, millions of images and
    CLIP / FID; ours from 3 settings, one seed, a few hundred training steps and a small digit classifier,
    so neighbouring ranks can swap between runs; the pair count under [3] says how many agree with the paper.
    (b) The paper trains noise and v-prediction on the discrete LDM-linear schedule as well as the cosine one;
    we train only the cosine versions, and noise prediction starts its sampling at t = 0.98.
    (c) No autoencoder: 8 x 8 digits stand in for latents. The text encoders are random and frozen, not
    pretrained; no EMA, no warm-up, no classifier-free guidance, and no scaling study: the model has under
    0.2 million parameters, the paper's largest 8 billion.
    (d) The paper's metrics get worse with fewer Euler steps, least for rectified flow. Here 6 of the 6 models
    score higher at 5 steps than at 25: a few large steps land near the average digit of the caption, which the
    judge rewards. The judge is a digit classifier, not CLIP, so this score does not measure sharpness.

Total time 138s
```
