"""
Stable Diffusion 3: Rectified Flow and MM-DiT from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Stable Diffusion 3: Rectified Flow and MM-DiT from Scratch in PyTorch (Esser et al., 2024).

Story: write the paper's one weighted loss for rectified flow, noise prediction and v-prediction and its
timestep densities; train the same small MM-DiT on captioned 8 x 8 digits under six formulations, sample each
with the Euler method at 5, 10 and 25 steps, and rank them by non-dominated sorting on a caption score and a
Frechet distance, as the paper ranks its 61 formulations; look at the validation loss per time level; test
caption dropout and sampling with a subset of the text encoders; provoke attention-logit growth and stop it
with QK RMSNorm; and check the timestep shift on digits copied to twice the size. The paper trains models of
up to 8 billion parameters on large captioned image sets in an autoencoder's latent space; this script
trains a 0.19-million-parameter model for 800 steps on 1,500 digits on one CPU, so its numbers show the
mechanisms at work, not the paper's values.
"""
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
TEMPLATES = ["a {}", "the digit {}", "a handwritten {}", "the handwritten digit {}", "number {}"]
VOCAB = ["<pad>", "a", "an", "the", "digit", "handwritten", "number"] + NUMBER_WORDS
CAPTION_LEN = 4


def caption(label, template):
    """The caption of a digit label (0..9) with one of the five templates, for example 'the digit seven'."""
    text = TEMPLATES[template].format(NUMBER_WORDS[label])
    return text.replace("a eight", "an eight")


def tokenize(texts, length=CAPTION_LEN):
    """Word ids of shape (len(texts), length), padded with 0 (the id of '<pad>')."""
    ids = torch.zeros(len(texts), length, dtype=torch.long)
    for i, text in enumerate(texts):
        words = text.split()[:length]
        ids[i, :len(words)] = torch.tensor([VOCAB.index(w) for w in words])
    return ids


def caption_tokens(labels, generator=None):
    """One caption per label, with a template drawn at random for each: word ids of shape (B, CAPTION_LEN)."""
    templates = torch.randint(len(TEMPLATES), (len(labels),), generator=generator)
    return tokenize([caption(int(l), int(k)) for l, k in zip(labels, templates)])


class FrozenTextEncoder(nn.Module):
    """A small frozen text encoder that stands in for the paper's pretrained ones (CLIP L/14, OpenCLIP bigG/14, T5).

    It is NOT pretrained: its weights are random and fixed by the seed, and nothing in it is trained. It maps word
    ids of shape (B, L) to hidden states of shape (B, L, width), where every word also sees the average of its
    caption, and padding positions are zero. With pooled set it also returns a pooled vector of shape (B, pooled),
    the way a CLIP text model does; without it (the T5 stand-in) it returns the hidden states only."""

    def __init__(self, width, pooled=None, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.emb = nn.Parameter(torch.randn(len(VOCAB), width, generator=g), requires_grad=False)
        self.mix = nn.Parameter(torch.randn(2 * width, width, generator=g) / math.sqrt(2 * width), requires_grad=False)
        self.pool = None
        if pooled is not None:
            self.pool = nn.Parameter(torch.randn(width, pooled, generator=g) / math.sqrt(width), requires_grad=False)

    def forward(self, tokens):
        mask = (tokens != 0).float()[..., None]
        e = self.emb[tokens] * mask
        ctx = e.sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp(min=1)
        h = torch.tanh(torch.cat([e, ctx.expand_as(e)], -1) @ self.mix) * mask
        if self.pool is None:
            return h
        return (h.sum(1) / mask.sum(1).clamp(min=1)) @ self.pool, h


def make_text_encoders():
    """The three frozen text encoders (clip_l, clip_g, t5): widths 16, 32 and 64; the first two also pool."""
    return FrozenTextEncoder(16, 16, seed=1), FrozenTextEncoder(32, 32, seed=2), FrozenTextEncoder(64, None, seed=3)


def load_digits(n_test=297):
    """The 1,797 handwritten digits of scikit-learn as images of shape (n, 1, 8, 8), normalised with the mean and
    standard deviation of the training images (one number each), as the paper normalises its latents.

    Returns (x_train, y_train, x_test, y_test, mean, std); the last n_test images are the test set."""
    import dml_data
    d = dml_data.load("sklearn-digits")
    x = torch.tensor(d.data, dtype=torch.float32).reshape(-1, 1, 8, 8) / 16.0
    y = torch.tensor(d.target, dtype=torch.long)
    mean, std = x[:-n_test].mean(), x[:-n_test].std()
    x = (x - mean) / std
    return x[:-n_test], y[:-n_test], x[-n_test:], y[-n_test:], mean.item(), std.item()


def bcast(t, x):
    """Reshape times t of shape (B,) to (B, 1, 1, ...) so that they broadcast against x of shape (B, ...)."""
    return t.reshape(-1, *([1] * (x.dim() - 1)))


def timestep_embedding(t, dim, max_period=10000.0):
    """Sinusoidal encoding of times t of shape (B,) in [0, 1] (scaled by 1000 first): cosines then sines, (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32) / half)
    args = 1000.0 * t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def show_digits(x, mean, std, per_row=10):
    """Text picture of normalised images x of shape (n, 1, 8, 8): darker characters for brighter pixels."""
    shades = " .:-=+*#%@"
    img = ((x.reshape(-1, 8, 8) * std + mean).clamp(0, 1) * (len(shades) - 1)).round().long()
    rows = []
    for start in range(0, len(img), per_row):
        block = img[start:start + per_row]
        for line in range(8):
            rows.append("    " + "  ".join("".join(shades[v] for v in im[line].tolist()) for im in block))
        rows.append("")
    return "\n".join(rows[:-1])


STEPS, HIDDEN, DEPTH, HEADS, BATCH, LR = 800, 48, 2, 2, 32, 3e-3
N_EVAL, EVAL_STEPS = 300, (5, 10, 25)
# (name, training arguments, sampling start, the paper's rank averaged over its 24 settings or None if not listed)
FORMULATIONS = [
    ("rf", dict(form="rf", sampler="uniform"), 1.0, 5.67),
    ("rf/lognorm(0.00, 1.00)", dict(form="rf", sampler="lognorm", m=0.0, s=1.0), 1.0, 1.54),
    ("rf/mode(1.29)", dict(form="rf", sampler="mode", s=1.29), 1.0, 2.75),
    ("rf/cosmap", dict(form="rf", sampler="cosmap"), 1.0, 4.13),
    ("v/cos", dict(form="v/cos", sampler="uniform"), 1.0, 9.17),
    ("eps/cos", dict(form="eps/cos", sampler="uniform"), 0.98, None),
]


def section(title, t0):
    print(f"\n{title}   [{time.time() - t0:.0f}s]")


def train_judge(x, y, steps=600, seed=0):
    """A small digit classifier, the stand-in for CLIP and Inception: its probabilities give the caption score and
    its hidden layer the features for the Frechet distance."""
    torch.manual_seed(seed)
    feat = nn.Sequential(nn.Flatten(), nn.Linear(64, 128), nn.ReLU())
    head = nn.Linear(128, 10)
    opt = torch.optim.Adam(list(feat.parameters()) + list(head.parameters()), lr=3e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(len(x), (128,), generator=g)
        loss = F.cross_entropy(head(feat(x[idx])), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return feat, head


def frechet(a, b):
    a, b = a.double(), b.double()
    ca, cb = torch.cov(a.T), torch.cov(b.T)
    cross = torch.linalg.eigvals(ca @ cb).real.clamp(min=0).sqrt().sum()
    return (((a.mean(0) - b.mean(0)) ** 2).sum() + torch.trace(ca) + torch.trace(cb) - 2 * cross).item()


def judge_scores(judge, x, labels, ref_feats):
    """(caption score: mean probability of the captioned digit, Frechet distance of features to the test digits)."""
    feat, head = judge
    with torch.no_grad():
        h = feat(x)
        p = torch.softmax(head(h), 1)[torch.arange(len(labels)), labels].mean().item()
        return p, frechet(h, ref_feats)


def zero_encoder(enc):
    """An encoder whose outputs are all zeros, as when the paper drops it."""
    def run(tokens):
        out = enc(tokens)
        return tuple(torch.zeros_like(o) for o in out) if isinstance(out, tuple) else torch.zeros_like(out)
    return run


def main():
    t0 = time.time()
    torch.set_num_threads(1)
    x_train, y_train, x_test, y_test, mean, std = load_digits()
    enc = make_text_encoders()
    judge = train_judge(x_train, y_train)
    with torch.no_grad():
        ref_feats = judge[0](x_test)
        test_acc = (judge[1](ref_feats).argmax(1) == y_test).float().mean().item()
    real_score = judge_scores(judge, x_test, y_test, judge[0](x_train))
    print(f"Data: {len(x_train):,} training and {len(x_test)} test digits, 8 x 8, normalised with mean {mean:.3f} and std {std:.3f}.")
    print(f"Captions: 5 templates per digit ('{caption(7, 1)}', '{caption(8, 2)}', ...), 3 frozen random text encoders.")
    print(f"Judge (stand-in for CLIP and Inception features): test accuracy {100 * test_acc:.1f}%; real test digits get")
    print(f"caption score {real_score[0]:.3f} and Frechet distance {real_score[1]:.2f} to the training digits.")

    # ---- 1. One loss, three weightings ----
    section("[1] One weighted noise-prediction loss: the factor -1/2 w_t lambda'_t multiplying ||eps_theta - eps||^2", t0)
    t = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64)
    for form, path, w in (("rf", "rf", lambda t, lam: t / (1 - t)),
                          ("eps/cos", "cos", lambda t, lam: 1 / torch.cosh(lam / 2)),
                          ("v/cos", "cos", lambda t, lam: torch.exp(-lam / 2))):
        lam, dlam = log_snr(t, path)
        f = (-0.5 * w(t, lam) * dlam).tolist()
        print(f"    {form:8s} at t = 0.1, 0.5, 0.9: {f[0]:8.3f} {f[1]:8.3f} {f[2]:8.3f}")
    print("    rf: 1 / (1 - t)^2, which is the plain velocity loss ||v - (eps - x0)||^2. eps/cos: the constant pi, the plain")
    print("    noise loss. v/cos: pi / (2 cos^2(pi t / 2)), pi / 2 times the plain v loss. Same family, different weights.")

    # ---- 2. Timestep samplers ----
    section("[2] Training-time densities (200,000 draws each): share of times per tenth of [0, 1]", t0)
    g = torch.Generator().manual_seed(1)
    for name, kw in (("uniform", {}), ("lognorm(0, 1)", dict(m=0.0, s=1.0)), ("lognorm(0.5, 0.6)", dict(m=0.5, s=0.6)),
                     ("mode(1.29)", dict(s=1.29)), ("cosmap", {})):
        ts = sample_timesteps(200000, name.split("(")[0], g, **kw)
        hist = (torch.histc(ts, bins=10, min=0, max=1) / len(ts) * 100).tolist()
        print(f"    {name:18s} " + " ".join(f"{h:4.1f}" for h in hist) + f"   mean {ts.mean().item():.3f}")
    print("    Logit-normal empties the ends and fills the middle; mode keeps some mass at the ends; m > 0 leans to noise.")

    # ---- 3. Six formulations ----
    labels = torch.arange(N_EVAL) % 10
    noise = torch.randn(N_EVAL, 1, 8, 8, generator=torch.Generator().manual_seed(2))
    c_vec, c_ctxt = text_conditioning(caption_tokens(labels, torch.Generator().manual_seed(3)), enc)
    section(f"[3] Six formulations, one MM-DiT (hidden {HIDDEN}, depth {DEPTH}, {HEADS} heads, QK RMSNorm), {STEPS} AdamW steps"
            f" of {BATCH}, lr {LR:g}, caption dropout 46.4%", t0)
    models, results = {}, {}
    for name, kw, t_max, _ in FORMULATIONS:
        torch.manual_seed(0)
        net = MMDiT(hidden=HIDDEN, depth=DEPTH, n_heads=HEADS)
        t1 = time.time()
        train_flow(net, x_train, y_train, enc, STEPS, batch_size=BATCH, lr=LR, seed=0, **kw)
        models[name] = net
        row = []
        with torch.no_grad():
            for n in EVAL_STEPS:
                xs, path = euler_sample(lambda z, t: net(z, t, c_vec, c_ctxt), noise, n, kw["form"], t_max=t_max)
                row.append(judge_scores(judge, xs, labels, ref_feats) + (path.mean().item(),))
        results[name] = row
        start = "" if t_max == 1.0 else f", sampled from t = {t_max}"
        print(f"  {name:24s} trained in {time.time() - t1:4.1f}s{start}")
        print("      " + "   ".join(f"{n:2d} steps: score {s:.3f} Frechet {f:5.2f} path {p:5.2f}" for n, (s, f, p) in zip(EVAL_STEPS, row)))
    print(f"    {sum(p.numel() for p in net.parameters()):,} parameters each; score = mean judge probability of the captioned digit")
    print("    (higher is better, the CLIP-score stand-in); Frechet = distance of judge features to the test digits (lower is")
    print("    better, the FID stand-in); path = mean of the sum of |v dt| over the Euler steps.")
    names = [f[0] for f in FORMULATIONS]
    ranks = {n: [] for n in names}
    for k, n_steps in enumerate(EVAL_STEPS):
        r = nondominated_rank([results[n][k][0] for n in names], [results[n][k][1] for n in names])
        for n, v in zip(names, r):
            ranks[n].append(v)
    print("\n    Non-dominated sorting on (score, Frechet), one ranking per number of steps, ranks averaged:")
    print(f"    {'formulation':24s} {'5 steps':>8s} {'10 steps':>9s} {'25 steps':>9s} {'average':>8s}   paper (24 settings)")
    for name, _, _, paper in sorted(FORMULATIONS, key=lambda f: sum(ranks[f[0]])):
        rk = ranks[name]
        print(f"    {name:24s} {rk[0]:8d} {rk[1]:9d} {rk[2]:9d} {sum(rk) / len(rk):8.2f}   {paper if paper else 'not in its ranking'}")
    listed = [f for f in FORMULATIONS if f[3] is not None]
    pairs = [(a, b) for i, a in enumerate(listed) for b in listed[i + 1:]]
    agree = sum((sum(ranks[a[0]]) - sum(ranks[b[0]])) * (a[3] - b[3]) > 0 for a, b in pairs)
    ties = sum(sum(ranks[a[0]]) == sum(ranks[b[0]]) for a, b in pairs)
    print("    The paper ranks 61 formulations; among the five listed here its order is rf/lognorm(0, 1), rf/mode(1.29),")
    print(f"    rf/cosmap, rf, v/cos. Of the {len(pairs)} pairs of these five, {agree} are ordered as in the paper here"
          f" ({ties} tied, {len(pairs) - agree - ties} reversed).")
    print("    Our ranks come from three settings, one seed and 300 samples: read them as a small rerun.")

    best = models["rf/lognorm(0.00, 1.00)"]
    show_lab = torch.arange(10)
    sv, sc = text_conditioning(tokenize([caption(k, 1) for k in range(10)]), enc)
    with torch.no_grad():
        xs, _ = euler_sample(lambda z, t: best(z, t, sv, sc), noise[:10], 25)
    print("\n    rf/lognorm(0.00, 1.00), 25 Euler steps, captions 'the digit zero' ... 'the digit nine':")
    print(show_digits(xs, mean, std))

    # ---- 4. Stratified validation loss ----
    section("[4] Validation loss per time level (the four rectified-flow models; all use the same velocity loss)", t0)
    levels = torch.linspace(0, 1, 8)
    g = torch.Generator().manual_seed(4)
    v_eps = torch.randn(x_test.shape, generator=g)
    vv, vc = text_conditioning(caption_tokens(y_test, g), enc)
    print("    t:                       " + " ".join(f"{t:6.3f}" for t in levels.tolist()) + "   mean of t < 1")
    for name in names[:4]:
        losses = []
        with torch.no_grad():
            for t in levels.tolist():
                tt = torch.full((len(x_test),), t)
                z = (1 - t) * x_test + t * v_eps
                out = models[name](z, tt, vv, vc)
                losses.append(((out - (v_eps - x_test)) ** 2).flatten(1).sum(1).mean().item())
        print(f"    {name:24s} " + " ".join(f"{v:6.2f}" for v in losses) + f"   {sum(losses[:-1]) / 7:6.2f}")
    print("    As in the paper, the levels are equally spaced and the average leaves out t = 1. The ends are dominated by")
    print("    noise no model can predict; logit-normal training trades the ends for the middle.")

    # ---- 5. Caption dropout and flexible text encoders ----
    section("[5] Caption dropout and using a subset of the text encoders", t0)
    tok = caption_tokens(torch.arange(20000) % 10, torch.Generator().manual_seed(5))
    for p in (0.464, 0.463):
        v, c = text_conditioning(tok, enc, p, torch.Generator().manual_seed(6))
        empty = ((v.abs().sum(1) == 0) & (c.abs().sum((1, 2)) == 0)).float().mean().item()
        print(f"    drop each encoder with p = {p}: {100 * empty:.2f}% of captions lose all three (p^3 = {100 * p ** 3:.2f}%)")
    tok_eval = caption_tokens(labels, torch.Generator().manual_seed(3))
    clip_l, clip_g, t5 = enc
    for name, encs in (("all three encoders", enc), ("without T5 (zeros)", (clip_l, clip_g, zero_encoder(t5))),
                       ("T5 only", (zero_encoder(clip_l), zero_encoder(clip_g), t5)),
                       ("no text (empty prompt)", (zero_encoder(clip_l), zero_encoder(clip_g), zero_encoder(t5)))):
        v, c = text_conditioning(tok_eval, encs)
        with torch.no_grad():
            xs, _ = euler_sample(lambda z, t: best(z, t, v, c), noise, 25)
        s, f = judge_scores(judge, xs, labels, ref_feats)
        print(f"    rf/lognorm(0.00, 1.00), {name:24s}: score {s:.3f}  Frechet {f:5.2f}")
    print("    The paper drops T5 at inference to save memory: aesthetics hold (50% win rate), prompt adherence drops a")
    print("    little (46%) and typography most (38%). Here every encoder sees the same four words, so each carries the digit.")

    # ---- 6. QK-normalisation ----
    lr_hot, steps_hot = 3e-2, 300
    section(f"[6] QK-normalisation: rf/lognorm(0, 1) at a learning rate of {lr_hot:g} ({steps_hot} steps), with and without", t0)
    g = torch.Generator().manual_seed(7)
    idx = torch.arange(64)
    pv, pc = text_conditioning(caption_tokens(y_train[idx], g), enc)
    pz = 0.5 * x_train[idx] + 0.5 * torch.randn(64, 1, 8, 8, generator=g)
    pt = torch.full((64,), 0.5)
    for qk in (False, True):
        torch.manual_seed(0)
        net = MMDiT(hidden=HIDDEN, depth=DEPTH, n_heads=HEADS, qk_norm=qk)
        rows = []
        for k in range(3):
            losses = train_flow(net, x_train, y_train, enc, steps_hot // 3, sampler="lognorm", batch_size=BATCH, lr=lr_hot, seed=10 + k)
            with torch.no_grad():
                net(pz, pt, pv, pc)
            logits = net.blocks[-1].last_logits
            prob = torch.softmax(logits, -1)
            entropy = -(prob * torch.log(prob + 1e-12)).sum(-1).mean().item()
            rows.append(f"step {(k + 1) * steps_hot // 3}: max |logit| {logits.abs().max().item():8.1f}, entropy {entropy:.2f},"
                        f" loss {sum(losses[-20:]) / 20:6.1f}")
        print(f"    qk_norm={str(qk):5s}  " + "\n                    ".join(rows))
    print(f"    Attention over {16 + 2 * CAPTION_LEN} tokens has entropy at most log {16 + 2 * CAPTION_LEN} = {math.log(16 + 2 * CAPTION_LEN):.2f}."
          " The paper sees logits grow in the last blocks")
    print("    of its 2B model when it fine-tunes at high resolution in bf16, and RMSNorm on Q and K stops it. In full")
    print("    precision on CPU the same growth needs a learning rate ten times the one used in [3].")

    # ---- 7. The timestep shift ----
    section("[7] The resolution-dependent timestep shift", t0)
    g = torch.Generator().manual_seed(8)
    c_true = 0.4
    for n in (64, 256):
        for t in ((0.5,) if n == 64 else (0.5, float(shift_timesteps(torch.tensor(0.5), math.sqrt(n / 64))))):
            z = (1 - t) * c_true + t * torch.randn(4000, n, generator=g)
            est = z.mean(1) / (1 - t)
            print(f"    constant image, n = {n:3d} pixels, t = {t:.3f}: std of the estimate of c {est.std().item():.4f},"
                  f" formula t / (1 - t) / sqrt(n) = {t / (1 - t) / math.sqrt(n):.4f}")
    print("    4 times the pixels at the same t halve the uncertainty; the shift with alpha = sqrt(256 / 64) = 2 restores it.")
    big = x_test.repeat_interleave(2, 2).repeat_interleave(2, 3)
    print(f"\n    Digits copied to 16 x 16 (each pixel 2 x 2), noised at t_m, then averaged back to 8 x 8 and given to the")
    print("    8 x 8 model at t_n = shift(t_m, 1 / 2). Error of the model's estimate of x0 (sum of squares per digit):")
    for t_m in (0.3, 0.5, 0.7, 0.9):
        t_n = float(shift_timesteps(torch.tensor(t_m), 0.5))
        e16 = torch.randn(big.shape, generator=g)
        y = F.avg_pool2d((1 - t_m) * big + t_m * e16, 2) / (1 - t_m / 2)
        e8 = torch.randn(x_test.shape, generator=g)
        errs = []
        with torch.no_grad():
            for z, t in ((y, t_n), ((1 - t_n) * x_test + t_n * e8, t_n), ((1 - t_m) * x_test + t_m * e8, t_m)):
                v = best(z, torch.full((len(z),), t), vv, vc)
                errs.append(((z - t * v - x_test) ** 2).flatten(1).sum(1).mean().item())
        print(f"    t_m = {t_m}: t_n = {t_n:.3f}; 16 x 16 at t_m {errs[0]:6.2f}   8 x 8 at t_n {errs[1]:6.2f}   8 x 8 at t_m {errs[2]:6.2f}")
    print("    A 16 x 16 copy at t_m is exactly as noisy as an 8 x 8 digit at the earlier time t_n, the inverse shift.")
    print("    Copied pixels are the extreme case of correlated neighbours; the paper uses alpha = 3.0 at 1024 x 1024, and")
    print("    its human raters prefer shifts above 1.5 there.")

    section("What matches the paper and what does not", t0)
    print("    Matches: one weighted noise-prediction loss covers rectified flow, noise prediction and v-prediction; text")
    print("    conditioning through a joint attention with separate weights per modality learns to draw the captioned digit;")
    print("    caption dropout of 46.4% per encoder leaves about 10% of the captions empty and lets the model run without")
    print("    T5; QK RMSNorm keeps attention logits bounded when they otherwise grow; the shift formula is exact for")
    print("    images whose pixels are copied.")
    print("    Read with care: (a) the paper's ranking of formulations comes from 24 settings, millions of images and")
    print("    CLIP / FID; ours from 3 settings, one seed, a few hundred training steps and a small digit classifier,")
    print("    so neighbouring ranks can swap between runs; the pair count under [3] says how many agree with the paper.")
    print("    (b) The paper trains noise and v-prediction on the discrete LDM-linear schedule as well as the cosine one;")
    print("    we train only the cosine versions, and noise prediction starts its sampling at t = 0.98.")
    print("    (c) No autoencoder: 8 x 8 digits stand in for latents. The text encoders are random and frozen, not")
    print("    pretrained; no EMA, no warm-up, no classifier-free guidance, and no scaling study: the model has under")
    print("    0.2 million parameters, the paper's largest 8 billion.")
    few = sum(results[n][0][0] > results[n][2][0] for n in names)
    print(f"    (d) The paper's metrics get worse with fewer Euler steps, least for rectified flow. Here {few} of the 6 models")
    print("    score higher at 5 steps than at 25: a few large steps land near the average digit of the caption, which the")
    print("    judge rewards. The judge is a digit classifier, not CLIP, so this score does not measure sharpness.")
    print(f"\nTotal time {time.time() - t0:.0f}s")


main()

