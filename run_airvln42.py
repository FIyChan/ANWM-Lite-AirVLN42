"""Train Paper-Lite on official AirVLN shard 42 and compare four-frame rollouts."""
import argparse
import csv
import io
import pickle
import tarfile
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from codec import load_codec, pretrain
from dataset import image_tensor
from ffp import SceneProjection
from gaussian import create_diffusion
from run import model_for


def read_tracks(path):
    tracks = []
    with tarfile.open(path, "r:") as archive:
        for member in archive.getmembers():
            if Path(member.name).name != "traj_data.pkl":
                continue
            # Only use a trusted original ANWM archive.
            raw = pickle.load(archive.extractfile(member))
            prefix = member.name.rsplit("/", 1)[0]
            n, h, w = raw["depth"].shape
            images = np.empty((n, 128, 128, 3), np.uint8)
            depths = np.empty((n, 128, 128), np.float32)
            for i in range(n):
                name = str(raw["images"][i])
                data = archive.extractfile(f"{prefix}/{name}.jpg").read()
                with Image.open(io.BytesIO(data)) as frame:
                    if frame.size != (w, h):
                        raise ValueError("RGB and registered depth sizes differ")
                    images[i] = frame.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
                depths[i] = Image.fromarray(raw["depth"][i]).resize((128, 128), Image.Resampling.NEAREST)
            k = raw["K"]
            scale = np.array([128/w, 128/h])
            intrinsics = np.r_[k.diagonal()[:2]*scale, (k[:2, 2]+.5)*scale-.5]
            tracks.append(dict(rgb=images, depth=depths, intrinsics=intrinsics,
                               pose=raw["pose"], point=raw["point"], yaw=raw["yaw"].reshape(-1),
                               name=prefix))
            del raw
    if len(tracks) != 2:
        raise ValueError("This pilot expects the two trajectories in shard 42")
    return sorted(tracks, key=lambda t: len(t["rgb"]), reverse=True)


def action(track, anchor, target):
    displacement = track["point"][target] - track["point"][anchor]
    yaw = track["yaw"][anchor]
    co, si = np.cos(yaw), np.sin(yaw)
    local = displacement @ np.array([[co, -si, 0.], [si, co, 0.], [0., 0., 1.]])
    low = np.array([-2.5, -4., -3.])
    high = np.array([5., 4., 3.])
    xyz = 2 * (local/3.30 - low)/(high-low) - 1
    angle = (track["yaw"][target] - yaw + np.pi) % (2*np.pi) - np.pi
    return np.r_[xyz, angle].astype(np.float32)


def observations(track, anchor):
    ix = slice(anchor-3, anchor+1)
    scene = SceneProjection(track["rgb"][ix], track["depth"][ix], track["pose"][ix], track["intrinsics"])
    return scene, image_tensor(track["rgb"][ix])*2-1


@torch.no_grad()
def conditions(vae, track, anchor, target, history, scene, device):
    projected, mask = scene.render(track["pose"][target])
    proj = image_tensor(projected)[None].to(device)*2-1
    kwargs = dict(y=torch.from_numpy(action(track, anchor, target))[None].to(device),
                  rel_t=torch.tensor([(target-anchor)/128.], device=device),
                  x_cond=vae.encode_latent(history.to(device))[None],
                  x_supervised=vae.encode_latent(proj))
    return kwargs, projected, mask


def fit(train, epochs, vae, device, output):
    model = model_for(128).to(device)
    ema = deepcopy(model).requires_grad_(False).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=8e-5)
    diff = create_diffusion("")
    rng = np.random.default_rng(23)
    for epoch in range(epochs):
        for anchor in rng.permutation(np.arange(3, len(train["rgb"])-16)):
            target = int(rng.integers(max(0,anchor-64), min(len(train["rgb"]),anchor+65)))
            scene, history = observations(train, anchor)
            kwargs, _, _ = conditions(vae, train, anchor, target, history, scene, device)
            with torch.no_grad():
                x = vae.encode_latent(image_tensor(train["rgb"][target])[None].to(device)*2-1)
            t = torch.randint(diff.num_timesteps, (1,), device=device)
            loss = diff.training_losses(model, x, t, kwargs)["loss"].mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
            opt.step()
            with torch.no_grad():
                for a,b in zip(ema.parameters(),model.parameters()):
                    a.lerp_(b,.01)
        print("CDiT epoch", epoch+1, flush=True)
    torch.save(dict(ema=ema.state_dict(), size=128, epochs=epochs,
                    action_convention="airvln16_yaw_local",train=train["name"]), output/"airvln_cdit.pt")
    return ema


@torch.no_grad()
def evaluate(track, model, vae, device, output):
    diff = create_diffusion("25")
    rows = []
    for start in (3, len(track["rgb"])//2, len(track["rgb"])-5):
        scene, history = observations(track, start)
        torch.manual_seed(7)
        canvas = Image.new("RGB",(512,4*148),"white")
        draw = ImageDraw.Draw(canvas)
        for step in range(1,5):
            i = start+step
            kwargs, proj, mask = conditions(vae,track,i-1,i,history,scene,device)
            z = diff.p_sample_loop(model.forward,(1,4,16,16),model_kwargs=kwargs,
                                   device=device,clip_denoised=False,progress=False)
            pred = vae.decode_latent(z)[0].clamp(-1,1).cpu()
            history = torch.cat((history[1:], pred[None]))
            gt = image_tensor(track["rgb"][i])
            old = image_tensor(track["rgb"][start])
            rgb = (pred+1)/2
            rows.append((start,step,mask.mean(),(rgb-gt).abs().mean().item(),(old-gt).abs().mean().item()))
            pixels = (rgb.permute(1,2,0)*255).round().byte().numpy()
            for j,(label,img) in enumerate(zip(("Start","FFP","Paper-Lite","Reference"),
                    (track["rgb"][start],proj,pixels,track["rgb"][i]))):
                y = (step-1)*148
                draw.text((j*128+3,y+2),f"{step} {label}",fill="black")
                canvas.paste(Image.fromarray(img),(j*128,y+20))
        canvas.save(output/f"window_{start}.png")
    with (output/"metrics.csv").open("w",newline="") as handle:
        writer=csv.writer(handle)
        writer.writerow(["anchor","step","coverage","model_mae","hold_mae"])
        writer.writerows(rows)
    print("All windows, mean coverage / model MAE / hold MAE", np.mean(np.array(rows)[:,2:],axis=0))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--out",type=Path,default=Path("results_airvln42"))
    parser.add_argument("--epochs",type=int,default=1)
    parser.add_argument("--vae-epochs",type=int,default=5)
    parser.add_argument("--evaluate-weights",type=Path,help="Directory with the two existing AirVLN checkpoints")
    args=parser.parse_args()
    if min(args.epochs,args.vae_epochs)<1:
        parser.error("Epochs must be positive")
    args.out.mkdir(parents=True,exist_ok=False)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(23)
    train,val=read_tracks(args.data)
    print("Train:",train["name"],"Holdout:",val["name"],flush=True)
    if args.evaluate_weights:
        state = torch.load(args.evaluate_weights/"airvln_cdit.pt",map_location=device,weights_only=True)
        if state["train"] != train["name"] or state["action_convention"] != "airvln16_yaw_local":
            raise ValueError("Checkpoint does not match this pilot")
        model = model_for(state["size"]).to(device).eval()
        model.load_state_dict(state["ema"])
        vae = load_codec(args.evaluate_weights/"airvln_vae.pt",device)
        evaluate(val,model,vae,device,args.out)
        return
    vae_path=args.out/"airvln_vae.pt"
    pretrain(image_tensor(train["rgb"])*2-1,vae_path,args.vae_epochs,device)
    vae=load_codec(vae_path,device)
    model=fit(train,args.epochs,vae,device,args.out)
    evaluate(val,model,vae,device,args.out)


if __name__=="__main__":
    main()


