"""Opt-in Fontainebleau sampling. Existing training and pipelines are unchanged."""
import argparse
import csv
import logging
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONFIG = ROOT / 'configs' / 'conditional_difference.yaml'


def make_plan(settings, target, count, film_only):
    if not 1 <= count <= settings['seeds_per_target']:
        raise ValueError('Count outside configured seed block')
    s = settings['sampling']
    c = settings['conditioning']
    if not 0 <= s['t_cut'] < s['n_steps'] or s['threshold'] != 0.5:
        raise ValueError('Invalid cutoff or OFF threshold')
    jobs = []
    for name, spec in settings['targets'].items():
        if target not in (name, 'all'):
            continue
        weight = 0.0 if film_only else spec['w']
        for seed in range(settings['seed_start'], settings['seed_start'] + count):
            jobs.append(dict(core=name, phi=spec['phi'], seed=seed, w=weight,
                             high_z=c['poro_clip'], t_cut=s['t_cut'], threshold=s['threshold']))
    if not jobs:
        raise ValueError('No target selected')
    return jobs


def load_models(folder, settings, device):
    import torch
    from src.config import CFG
    from src.models.unet3d_film import UNetLatentCond
    from src.models.vqvae3d import VQVAE256Down4Light
    from src.training.latent_stats import load_latent_stats

    cfg = CFG(save_dir=str(folder), device=device, amp=False, **settings['conditioning'])
    for key in ('n_steps', 'beta_start', 'beta_end', 'eps_clip', 'clamp_x'):
        setattr(cfg, key, settings['sampling'][key])

    def state(filename, keys):
        ck = torch.load(folder / filename, map_location='cpu', weights_only=True)
        saved = ck.get('extra', {}).get('cfg', {})
        if tuple(saved.get('raw_shape', ())) != (480, 480, 480):
            raise ValueError(f'{filename}: expected a self-trained 480-cube Fontainebleau run')
        for key in ('patch_size', 'downsample_factor', 'embedding_dim', 'num_embeddings') + keys:
            if saved.get(key) != getattr(cfg, key):
                raise ValueError(f'{filename}: training setting {key} missing or incompatible; '
                                 'use matching checkpoints, not a renamed file')
        return ck['model_state_dict']

    weights = state('unet_final.pth', ('unet_base', 'unet_time_dim', 'poro_center',
                  'poro_scale', 'poro_clip', 'n_steps', 'beta_start', 'beta_end'))
    unet = UNetLatentCond(cfg.embedding_dim, base=cfg.unet_base, time_dim=cfg.unet_time_dim)
    unet.load_state_dict(weights)
    del weights
    ae = VQVAE256Down4Light(cfg.embedding_dim, cfg.num_embeddings, cfg.commitment_cost,
                           cfg.vae_base_ch, cfg.vae_max_ch)
    ae.load_state_dict(state('vqvae_final.pth', ('vae_base_ch', 'vae_max_ch')))
    mean, std = load_latent_stats(cfg, logging.getLogger(__name__))
    if (any(v.shape != (cfg.embedding_dim,) or not torch.isfinite(v).all() for v in (mean, std))
            or (std < 1e-6).any()):
        raise ValueError('Invalid channel statistics')
    torch.backends.cudnn.benchmark = False
    return cfg, ae.to(device).eval(), unet.to(device).eval(), mean, std


def main():
    settings = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', choices=[*settings['targets'], 'all'], default='cfb13')
    parser.add_argument('--count', type=int, default=1, help='Seeds per selected target')
    parser.add_argument('--film-only', action='store_true', help='Same target and seeds, w=0')
    parser.add_argument('--ckpt-dir', type=Path)
    parser.add_argument('--out', type=Path, help='New output directory; never overwritten')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--dry-run', action='store_true', help='Print plan only; no checkpoints required')
    args = parser.parse_args()
    try:
        jobs = make_plan(settings, args.target, args.count, args.film_only)
    except ValueError as error:
        parser.error(str(error))
    if args.dry_run:
        print(f'{len(jobs)} planned samples; P >= 0.5 only; no AQB or TP')
        for row in jobs[::args.count]:
            print(row, 'last_seed:', row['seed'] + args.count - 1)
        return
    if args.ckpt_dir is None or args.out is None:
        parser.error('Provide --ckpt-dir and --out, or use --dry-run')
    if args.out.exists():
        parser.error('Choose a new --out directory')
    for name in ('unet_final.pth', 'vqvae_final.pth', 'latent_stats.npz'):
        if not (args.ckpt_dir / name).is_file():
            parser.error(f'Missing {name} in --ckpt-dir')

    import numpy as np
    from src.sampling.conditional_difference import sample_guided
    models = load_models(args.ckpt_dir, settings, args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / 'response.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=[*jobs[0], 'phi_OFF', 'file'])
        writer.writeheader()
        for row in jobs:
            prob = sample_guided(*models, phi=row['phi'], seed=row['seed'],
                                 w=row['w'], t_cut=row['t_cut'])
            if prob.shape != (models[0].patch_size,) * 3 or not np.isfinite(prob).all():
                raise ValueError('Invalid probability volume')
            mask = (prob >= row['threshold']).astype(np.uint8)
            name = f"{row['core']}_s{row['seed']}.npz"
            phi_off = float(mask.mean())
            np.savez_compressed(args.out / name, prob=prob, seg=mask, phi_OFF=phi_off, **row)
            writer.writerow(dict(row, phi_OFF=phi_off, file=name))
            print(name, 'phi_OFF:', phi_off, flush=True)


if __name__ == '__main__':
    main()
