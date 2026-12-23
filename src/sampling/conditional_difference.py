"""EXT3X conditional difference guidance for the repository's FiLM DDPM.

Adapted from ftb_extrap/ext3x/ext3x_sample.py:162-225. This module returns
probabilities only. It does not modify training, the UNet or the codebook.
"""
import numpy as np
import torch


def guided_noise(unet, x, t, low, high, *, step, w, t_cut):
    """Both predictions use exactly the same latent state and timestep."""
    eps_low = unet(x, t, low)
    if w == 0.0 or step < t_cut:
        return eps_low
    eps_high = unet(x, t, high)
    return eps_low + w * (eps_low - eps_high)


@torch.no_grad()
def sample_guided(cfg, ae, unet, lat_mean, lat_std, *, phi, seed, w, t_cut):
    """Sample one probability field using the public repository's VQ interface."""
    if ae.training or unet.training:
        raise ValueError('Sampling requires both models in eval mode')
    device = cfg.device
    torch.manual_seed(seed)
    np.random.seed(seed)
    betas = torch.linspace(cfg.beta_start, cfg.beta_end, cfg.n_steps, device=device)
    alphas = 1.0 - betas
    cumulative = torch.cumprod(alphas, dim=0)
    side = cfg.patch_size // cfg.downsample_factor
    x = torch.randn(1, cfg.embedding_dim, side, side, side, device=device)
    target = torch.tensor([phi], dtype=torch.float32, device=device)
    low = ((target - cfg.poro_center) / max(cfg.poro_scale, 1e-6)).clamp(
        -cfg.poro_clip, cfg.poro_clip)
    high = torch.full_like(low, cfg.poro_clip)  # normalized limit, not raw phi

    for i in range(cfg.n_steps - 1, -1, -1):
        t = torch.full((1,), i, device=device, dtype=torch.long)
        eps = guided_noise(unet, x, t, low, high, step=i, w=w, t_cut=t_cut)
        if cfg.eps_clip > 0:
            eps = eps.clamp(-cfg.eps_clip, cfg.eps_clip)
        alpha, alpha_bar = alphas[i], cumulative[i]
        z = torch.randn_like(x) if i > 0 else torch.zeros_like(x)
        x = (1.0 / torch.sqrt(alpha)) * (
            x - ((1.0 - alpha) / torch.sqrt(1.0 - alpha_bar)) * eps
        ) + torch.sqrt(betas[i]) * z
        if cfg.clamp_x > 0:
            x = x.clamp(-cfg.clamp_x, cfg.clamp_x)

    latent = x * lat_std[None, :, None, None, None] + lat_mean[None, :, None, None, None]
    # The repository's non-EMA VectorQuantizer takes only the latent tensor.
    quantized, _, _ = ae.vq(latent)
    prob = torch.sigmoid(ae.decoder(quantized))
    return prob[0, 0].float().cpu().numpy()
