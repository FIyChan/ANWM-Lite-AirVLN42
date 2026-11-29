"""Paper-method training and offline visual rollout on prepared QueensCAMP sequences."""
import argparse
import csv
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cdit import CDiT
from codec import load_codec, pretrain
from dataset import FlightWindows, image_tensor
from ffp import SceneProjection
from gaussian import create_diffusion
from geometry import relative_action


def model_for(size):
    return CDiT(input_size=size//8, context_size=4, in_channels=4,
                hidden_size=128, depth=4, num_heads=4, patch_size=2)


def observed(data, start):
    sl = slice(start, start+4)
    scene = SceneProjection(data.rgb[sl], data.depth[sl], data.pose[sl], data.intrinsics)
    return scene, image_tensor(data.rgb[sl])*2-1


@torch.no_grad()
def condition(vae, history, scene, previous, target, offset, scales, device):
    projected, valid = scene.render(target)
    projected = image_tensor(projected)[None].to(device)*2-1
    action = relative_action(previous, target)
    action[:3] /= scales
    return dict(y=torch.from_numpy(action)[None].to(device),
                rel_t=torch.tensor([offset/128.0], device=device),
                x_cond=vae.encode_latent(history.to(device))[None],
                x_supervised=vae.encode_latent(projected)), valid


def valid_target(data, anchor, target, lo, hi):
    a,b = sorted((anchor, target))
    return lo <= target < hi and np.all(np.diff(data.times[a:b+1]) <= data.max_gap)


def train(args, data, vae, device, size):
    model = model_for(size).to(device)
    ema = deepcopy(model).requires_grad_(False).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=8e-5)
    diff = create_diffusion("")
    cutoff = int(len(data.rgb)*0.8)
    scales = np.maximum(np.array([np.abs(relative_action(data.pose[i],data.pose[i+1])[:3])
                                  for i in range(cutoff-1) if data.times[i+1]-data.times[i]<=data.max_gap]).mean(0),1e-4)
    rng = np.random.default_rng(args.seed)
    for epoch in range(args.epochs):
        losses = []
        for start in rng.permutation(data.starts):
            anchor = start+3
            choices = [o for o in range(-args.max_offset, args.max_offset+1) if o and
                       valid_target(data, anchor, anchor+o, 0, cutoff)]
            offset = int(rng.choice(choices))
            t = anchor+offset
            scene, history = observed(data,start)
            kw, _ = condition(vae,history,scene,data.pose[anchor],data.pose[t],offset,scales,device)
            with torch.no_grad():
                clean = vae.encode_latent(image_tensor(data.rgb[t])[None].to(device)*2-1)
            step = torch.randint(diff.num_timesteps,(1,),device=device)
            loss = diff.training_losses(model, clean, step, kw)["loss"].mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite diffusion loss")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
            opt.step()
            with torch.no_grad():
                for weight, live in zip(ema.parameters(),model.parameters()):
                    weight.lerp_(live,1-args.ema_decay)
            losses.append(loss.item())
        print("CDiT epoch",epoch+1,"mean loss",round(np.mean(losses),5),flush=True)
        temp = args.out/"cdit.tmp"
        torch.save(dict(ema=ema.state_dict(), size=size, scales=torch.from_numpy(scales),
                        codec=os.path.relpath(Path(args.vae).resolve(),args.out.resolve()) if Path(args.vae).exists() else args.vae,
                        local_codec=Path(args.vae).exists(), epoch=epoch+1),temp)
        temp.replace(args.out/"cdit.pt")


@torch.no_grad()
def generate(model, vae, diff, data, start, targets, scales, device, seed):
    torch.manual_seed(seed)
    scene, history = observed(data,start)
    previous = data.pose[start+3]
    side = history.shape[-1]//8
    for target in targets:
        kw, valid = condition(vae,history,scene,previous,target,1,scales,device)
        z = diff.p_sample_loop(model.forward,(1,4,side,side),clip_denoised=False,
                               model_kwargs=kw,device=device,progress=False)
        prediction = vae.decode_latent(z)[0].clamp(-1,1).cpu()
        history = torch.cat((history[1:],prediction[None]))
        previous = target
        yield prediction,valid


def infer(args, data, size, device):
    state = torch.load(args.out/"cdit.pt",map_location="cpu",weights_only=True)
    if state["size"] != size:
        raise ValueError("Checkpoint and image resolution differ")
    codec = str(args.out/state["codec"]) if state["local_codec"] else state["codec"]
    vae = load_codec(codec, device)
    model = model_for(size).to(device).eval()
    model.load_state_dict(state["ema"])
    diff = create_diffusion(str(args.steps))
    if not 0<=args.index<len(data.starts):
        raise ValueError("Start window outside validation split")
    start = data.starts[args.index]
    anchor = start+3
    if args.mode == "rank":
        import lpips
        paths = np.load(args.paths, allow_pickle=False)
        if paths.ndim!=4 or paths.shape[2:]!=(4,4) or min(paths.shape[:2])<1 or not np.isfinite(paths).all():
            raise ValueError("Expected finite candidate camera-to-world paths [N,T,4,4]")
        with Image.open(args.goal) as img:
            goal = image_tensor(np.array(img.convert("RGB").resize((size,size))))[None].to(device)*2-1
        metric = lpips.LPIPS(net="alex").to(device).eval()
        scores = []
        for path in paths:
            for end,_ in generate(model,vae,diff,data,start,path,state["scales"].numpy(),device,args.seed):
                pass
            with torch.no_grad():
                scores.append(metric(end[None].to(device),goal).item())
        print("LPIPS scores:", scores, "best candidate (0-based):", int(np.argmin(scores)))
        return
    if not valid_target(data,anchor,anchor+args.frames,0,len(data.rgb)):
        raise ValueError("Not enough contiguous recorded poses")
    folder = args.out/f"window_{args.index}"
    folder.mkdir(exist_ok=True)
    targets = data.pose[anchor+1:anchor+1+args.frames]
    rows=[]
    for i,(pred,valid) in enumerate(generate(model,vae,diff,data,start,targets,state["scales"].numpy(),device,args.seed),1):
        ref=data.rgb[anchor+i]
        rgb=(pred+1)/2
        mae=(rgb-image_tensor(ref)).abs().mean().item()
        pixels=(rgb.permute(1,2,0)*255).round().byte().numpy()
        Image.fromarray(np.concatenate((pixels,ref),axis=1)).save(folder/f"{i:03d}.png")
        rows.append((i,data.times[anchor+i]-data.times[anchor],valid.mean(),mae))
    with (folder/"metrics.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("step","seconds","coverage","mae"))
        writer.writerows(rows)
    print("Final step, seconds, coverage, MAE:",rows[-1],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["pretrain-vae","train","rollout","rank"])
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("results"))
    p.add_argument("--vae",default="stabilityai/sd-vae-ft-ema")
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--max-offset",type=int,default=16)
    p.add_argument("--steps",type=int,default=250)
    p.add_argument("--frames",type=int,default=32)
    p.add_argument("--index",type=int,default=0)
    p.add_argument("--seed",type=int,default=7)
    p.add_argument("--ema-decay",type=float,default=0.99)
    p.add_argument("--paths",type=Path)
    p.add_argument("--goal",type=Path)
    a=p.parse_args()
    if min(a.epochs,a.max_offset,a.frames)<1 or not 2<=a.steps<=1000 or not 0<=a.ema_decay<1:
        p.error("invalid epoch/horizon, diffusion steps or EMA decay")
    if a.mode=="rank" and (not a.paths or not a.goal):
        p.error("rank requires --paths and --goal")
    torch.manual_seed(a.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_mode=a.mode in ("pretrain-vae","train")
    data=FlightWindows(a.data,"train" if train_mode else "val",4)
    size=data.rgb.shape[1]
    if data.rgb.shape[2]!=size or size%16:
        raise ValueError("Expected square RGB with side divisible by 16")
    a.out.mkdir(exist_ok=True,parents=True)
    if a.mode=="pretrain-vae":
        pretrain(image_tensor(data.rgb[:int(len(data.rgb)*.8)])*2-1,a.out/"small_vae.pt",a.epochs,device)
    elif a.mode=="train":
        train(a,data,load_codec(a.vae,device),device,size)
    else:
        infer(a,data,size,device)


if __name__ == '__main__':
    main()
