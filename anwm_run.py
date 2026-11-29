"""Unified single-GPU ANWM workflow using pinned upstream implementations."""
import argparse
import csv
import shutil
import sys
import tarfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "official" / "ANWM.code"
MODELS = ("Lite", "CDiT-S/2", "CDiT-B/2", "CDiT-L/2", "CDiT-XL/2")


def prepare(args):
    """Extract trusted AirVLN shards and create independent split manifests."""
    data = args.data.resolve()
    split = args.splits.resolve()
    data.mkdir(parents=True, exist_ok=True)
    split.mkdir(parents=True, exist_ok=True)
    for archive in args.shards:
        with tarfile.open(archive, "r:*") as tar:
            for member in tar:
                path = PurePosixPath(member.name)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Unsafe archive path: {member.name}")
                if not member.isfile() or len(path.parts) < 2:
                    continue
                name = path.name
                if name != "traj_data.pkl" and not (path.suffix == ".jpg" and path.stem.isdigit()):
                    continue
                dest = data / path.parent.name / name
                if dest.parent.resolve().parent != data or dest.parent.is_symlink() or dest.is_symlink():
                    raise ValueError(f"Unsafe destination: {dest}")
                dest.parent.mkdir(exist_ok=True)
                with tar.extractfile(member) as src, dest.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
    tracks = {p.parent.name: len(list(p.parent.glob("*.jpg")))
              for p in data.glob("*/traj_data.pkl")}
    if not tracks:
        raise ValueError("No extracted trajectory folders found")
    official = UPSTREAM / "data" / "splits" / "airvln_16"
    if args.pilot:
        names = sorted(tracks, key=lambda n: (-tracks[n], n))
        if len(names) != 2:
            raise ValueError("Pilot requires exactly two trajectories")
        groups = {"train": names[:1], "test": names[1:]}
        print("Pilot holdout; NOT the official test split.")
    else:
        groups = {}
        for key in ("train", "test"):
            names = (official / key / "traj_names.txt").read_text().splitlines()
            groups[key] = [n for n in names if n in tracks]
        if set(groups["train"]) & set(groups["test"]):
            raise ValueError("Overlapping official split")
        print("Official split intersection with available local trajectories.")
    for key, names in groups.items():
        if not names:
            raise ValueError(f"No {key} trajectories; download matching official shards")
    for key, names in groups.items():
        folder = split / key
        folder.mkdir(exist_ok=True)
        (folder / "traj_names.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
        print(key, len(names), "trajectories", sum(tracks[n] for n in names), "frames")
    (split / "protocol.txt").write_text("pilot_holdout\n" if args.pilot else "official_subset\n")


def imports():
    if not (UPSTREAM / "anwm" / "model.py").is_file():
        raise SystemExit("Run git submodule update --init --recursive first")
    sys.path.insert(0, str(UPSTREAM))
    import torch
    import numpy as np
    from diffusers.models import AutoencoderKL
    from anwm.data.airvln import TrainingDataset, EvalDataset
    from anwm.model import CDiT, CDiT_models
    from anwm.diffusion import create_diffusion
    from anwm.rollout import model_forward_wrapper
    from anwm.utils import transform
    return torch, np, AutoencoderKL, TrainingDataset, EvalDataset, CDiT, CDiT_models, create_diffusion, model_forward_wrapper, transform


def make_model(args, CDiT, factories):
    common = dict(context_size=4, input_size=28, in_channels=4)
    if args.model == "Lite":
        return CDiT(hidden_size=128, depth=4, num_heads=4, patch_size=2, **common)
    return factories[args.model](**common)


def make_data(args, cls, transform, training):
    split = args.splits.resolve() / ("train" if training else "test")
    if not (split / "traj_names.txt").is_file():
        raise ValueError(f"Missing split manifest: {split}")
    return cls(data_folder=str(args.data.resolve()), data_split_folder=str(split),
               dataset_name="airvln_16", image_size=224, min_dist_cat=-64,
               max_dist_cat=64, len_traj_pred=16, traj_stride=1 if training else args.stride,
               context_size=4, transform=transform, normalize=True, goals_per_obs=4)


def train(args):
    from copy import deepcopy
    torch, np, VAE, TrainingDataset, _, CDiT, factories, diffusion_factory, _, transform = imports()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for training")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = make_data(args, TrainingDataset, transform, True)
    if not len(data):
        raise ValueError("No training windows")
    loader = torch.utils.data.DataLoader(data, batch_size=1, shuffle=True,
               num_workers=0, generator=torch.Generator().manual_seed(args.seed))
    vae = VAE.from_pretrained(args.vae).to(device).eval().requires_grad_(False)
    model = make_model(args, CDiT, factories).to(device)
    ema = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-5, weight_decay=0)
    diffusion = diffusion_factory("")
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "unified.pt"
    if checkpoint.exists():
        raise FileExistsError(f"Choose a new output directory: {checkpoint}")
    step = 0
    protocol_file = args.splits / "protocol.txt"
    protocol = protocol_file.read_text().strip() if protocol_file.exists() else "user_supplied"
    with (args.out / "loss.csv").open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "loss"])
        for epoch in range(args.epochs):
            for images, action, rel_time, projection in loader:
                images, action, rel_time, projection = [v.to(device) for v in (images, action, rel_time, projection)]
                with torch.no_grad():
                    b, t = images.shape[:2]
                    z = (vae.encode(images.flatten(0, 1)).latent_dist.sample() * 0.18215).unflatten(0, (b, t))
                    ffp = vae.encode(projection.flatten(0, 1)).latent_dist.sample() * 0.18215
                    goals = t - 4
                    history = z[:, :4].unsqueeze(1).expand(b, goals, 4, *z.shape[2:]).flatten(0, 1)
                    target = z[:, 4:].flatten(0, 1)
                kwargs = dict(y=action.flatten(0, 1), rel_t=rel_time.flatten(0, 1),
                              x_cond=history, x_supervised=ffp)
                times = torch.randint(diffusion.num_timesteps, (target.shape[0],), device=device)
                optimizer.zero_grad(set_to_none=True)
                loss = diffusion.training_losses(model, target, times, kwargs)["loss"].mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite diffusion loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
                with torch.no_grad():
                    for old, live in zip(ema.parameters(), model.parameters()):
                        old.lerp_(live, 0.0001)
                step += 1
                writer.writerow([step, loss.item()])
                handle.flush()
                if step == 1 or step % 10 == 0:
                    print(f"step={step} loss={loss.item():.5f}", flush=True)
                if step % args.save_every == 0 or step >= args.max_steps:
                    save_checkpoint(torch, checkpoint, model, ema, optimizer, args, step, protocol)
                if step >= args.max_steps:
                    return
        save_checkpoint(torch, checkpoint, model, ema, optimizer, args, step, protocol)


def save_checkpoint(torch, path, model, ema, optimizer, args, step, protocol):
    temp = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), ema=ema.state_dict(),
                    opt=optimizer.state_dict(), model_name=args.model,
                    vae=args.vae, image_size=224, train_steps=step,
                    protocol=protocol), temp)
    temp.replace(path)


def rollout(args):
    from PIL import Image
    torch, np, VAE, _, EvalDataset, CDiT, factories, diffusion_factory, forward, transform = imports()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for upstream rollout")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    # Only load trusted checkpoints; official checkpoint includes metadata.
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if state.get("model_name", args.model) != args.model or state.get("image_size", 224) != 224:
        raise ValueError("Checkpoint model or resolution mismatch")
    if state.get("vae", args.vae) != args.vae:
        raise ValueError("Checkpoint VAE mismatch")
    model = make_model(args, CDiT, factories)
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in state["ema"].items()}, strict=True)
    del state
    model = model.to(device).eval()
    vae = VAE.from_pretrained(args.vae).to(device).eval().requires_grad_(False)
    diffusion = diffusion_factory(str(args.sample_steps))
    data = make_data(args, EvalDataset, transform, False)
    if not len(data):
        raise ValueError("No evaluation windows")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "metrics.csv").open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["window", "step", "model_mae", "hold_mae"])
        for idx in range(min(args.windows, len(data))):
            _, history, truth, delta, ffp = data[idx]
            history = history.unsqueeze(0).to(device)
            hold = history[:, -1].clone()
            folder = args.out / f"window_{idx}"
            folder.mkdir(exist_ok=False)
            for i in range(args.frames):
                pred = forward((model, diffusion, vae), history, delta[i:i+1].unsqueeze(0),
                               1, 28, device, num_cond=4, num_goals=1,
                               x_supervised=ffp[i:i+1].unsqueeze(0))
                ref = truth[i:i+1].to(device)
                writer.writerow([idx, i+1, ((pred-ref).abs()/2).mean().item(),
                                 ((hold-ref).abs()/2).mean().item()])
                handle.flush()
                for name, tensor in (("prediction", pred), ("truth", ref), ("ffp", ffp[i:i+1])):
                    pixels = ((tensor[0].detach().cpu().clamp(-1, 1)+1)*127.5).round().byte().permute(1,2,0).numpy()
                    Image.fromarray(pixels).save(folder / f"{i+1:02d}_{name}.png")
                history = torch.cat((history[:, 1:], pred.unsqueeze(1)), dim=1)
    print("Rollout MAE and hold baseline saved; not the official benchmark.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--shards", nargs="+", type=Path, default=[])
    prep.add_argument("--data", type=Path, required=True)
    prep.add_argument("--splits", type=Path, required=True)
    prep.add_argument("--pilot", action="store_true")
    for command in ("train", "rollout"):
        s = sub.add_parser(command)
        s.add_argument("--data", type=Path, required=True)
        s.add_argument("--splits", type=Path, required=True)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--model", choices=MODELS, default="Lite")
        s.add_argument("--vae", default="stabilityai/sd-vae-ft-ema")
        s.add_argument("--seed", type=int, default=7)
        s.add_argument("--stride", type=int, default=80)
        if command == "train":
            s.add_argument("--epochs", type=int, default=1)
            s.add_argument("--max-steps", type=int, default=100)
            s.add_argument("--save-every", type=int, default=100)
        else:
            s.add_argument("--checkpoint", type=Path, required=True)
            s.add_argument("--sample-steps", type=int, default=250)
            s.add_argument("--frames", type=int, default=16)
            s.add_argument("--windows", type=int, default=3)
    a = p.parse_args()
    if a.command == "train" and min(a.epochs, a.max_steps, a.save_every) < 1:
        p.error("epochs, max-steps and save-every must be positive")
    if a.command == "rollout" and not (1 <= a.frames <= 16 and 2 <= a.sample_steps <= 1000 and min(a.windows, a.stride) >= 1):
        p.error("Invalid rollout configuration")
    {"prepare": prepare, "train": train, "rollout": rollout}[a.command](a)


if __name__ == "__main__":
    main()
