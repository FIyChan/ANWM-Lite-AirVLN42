"""Standalone ANWM-inspired learning workflow. No upstream repository required."""
import argparse
import csv
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from airvln_data import AirVLN, prepare
from cdit import CDiT, CDiT_models
from codec import load_codec, SmallVAE
from gaussian import create_diffusion

MODELS = ("Lite", *CDiT_models.keys())
DEFAULT_VAE = "stabilityai/sd-vae-ft-ema"


def make_model(name, size):
    common = dict(context_size=4, input_size=size//8, in_channels=4)
    if name == "Lite":
        return CDiT(hidden_size=128, depth=4, num_heads=4, patch_size=2, **common)
    return CDiT_models[name](**common)


@torch.no_grad()
def encode(vae, images):
    # Encode one frame at a time to limit peak memory.
    return torch.cat([vae.encode_latent(frame) for frame in images.split(1)], 0)


def training_loss(model, vae, diffusion, batch, device):
    history, truth, action, rel_t, ffp, _ = batch
    history, truth, action, rel_t, ffp = [x.to(device) for x in (history,truth,action,rel_t,ffp)]
    b, g = truth.shape[:2]
    with torch.no_grad():
        z_hist = encode(vae, history.flatten(0,1)).unflatten(0,(b,4))
        z_target = encode(vae, truth.flatten(0,1))
        z_ffp = encode(vae, ffp.flatten(0,1))
        z_hist = z_hist.unsqueeze(1).expand(b,g,4,*z_hist.shape[2:]).flatten(0,1)
    kwargs = dict(y=action.flatten(0,1), rel_t=rel_t.flatten(0,1),
                  x_cond=z_hist, x_supervised=z_ffp)
    t = torch.randint(diffusion.num_timesteps,(b*g,),device=device)
    return diffusion.training_losses(model,z_target,t,kwargs)["loss"].mean()


def device_for(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    return torch.device(name)


def train(args):
    device = device_for(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = AirVLN(args.data,args.splits/"train.txt",args.size,goals=4)
    loader = torch.utils.data.DataLoader(data,batch_size=1,shuffle=True,num_workers=0)
    vae = load_codec(args.vae,device)
    model = make_model(args.model,args.size).to(device)
    ema = deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(),lr=8e-5,weight_decay=0)
    diffusion = create_diffusion("")
    args.out.mkdir(parents=True,exist_ok=False)
    step = 0
    protocol = (args.splits/"protocol.txt").read_text().strip() if (args.splits/"protocol.txt").exists() else "custom"
    def save():
        temp = args.out/"unified.tmp"
        torch.save(dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),
                        model_name=args.model,size=args.size,vae=args.vae,steps=step,protocol=protocol),temp)
        temp.replace(args.out/"unified.pt")
    with (args.out/"loss.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["step","loss"])
        for epoch in range(args.epochs):
            for batch in loader:
                opt.zero_grad(set_to_none=True)
                loss=training_loss(model,vae,diffusion,batch,device)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
                opt.step()
                with torch.no_grad():
                    for old,live in zip(ema.parameters(),model.parameters()):
                        old.lerp_(live,0.0001)
                step+=1
                writer.writerow([step,loss.item()])
                f.flush()
                if step==1 or step%10==0:
                    print(f"step={step} loss={loss.item():.5f}",flush=True)
                if step%args.save_every==0 or step>=args.max_steps:
                    save()
                if step>=args.max_steps:
                    return
        save()


@torch.no_grad()
def rollout(args):
    device=device_for(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    state=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    size=state["size"]
    model=make_model(state["model_name"],size)
    model.load_state_dict(state["ema"],strict=True)
    model=model.to(device).eval()
    vae=load_codec(args.vae or state["vae"],device)
    if args.vae is not None and args.vae!=state["vae"]:
        raise ValueError("Use the same VAE as training")
    diffusion=create_diffusion(str(args.sample_steps))
    data=AirVLN(args.data,args.splits/"test.txt",size,training=False,stride=args.stride)
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/"metrics.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["window","step","coverage","model_mae","hold_mae"])
        for k in range(min(args.windows,len(data))):
            hist,truth,delta,_,ffp,coverage=data[k]
            hist=hist.to(device)
            hold=hist[-1].clone()
            folder=args.out/f"window_{k}"
            folder.mkdir()
            for i in range(args.frames):
                kwargs=dict(y=delta[i:i+1].to(device),rel_t=torch.tensor([1/128],device=device),
                            x_cond=encode(vae,hist)[None],x_supervised=encode(vae,ffp[i:i+1].to(device)))
                shape=(1,4,size//8,size//8)
                noise=torch.randn(shape,device=device)
                z=diffusion.p_sample_loop(model.forward,shape,noise,device=device,
                                         clip_denoised=False,model_kwargs=kwargs,progress=False)
                pred=vae.decode_latent(z)[0].clamp(-1,1)
                ref=truth[i].to(device)
                writer.writerow([k,i+1,float(coverage[i]),float((pred-ref).abs().mean()/2),
                                 float((hold-ref).abs().mean()/2)])
                f.flush()
                for name,img in (("prediction",pred),("truth",ref),("ffp",ffp[i])):
                    image=((img.cpu().clamp(-1,1)+1)*127.5).round().byte().permute(1,2,0).numpy()
                    Image.fromarray(image).save(folder/f"{i+1:02d}_{name}.png")
                hist=torch.cat([hist[1:],pred[None]],0)
    print("Local hold baseline and MAE saved; not paper benchmark.")


def smoke():
    """Offline synthetic tensor check, not a trained model or paper reproduction."""
    torch.manual_seed(7)
    torch.set_num_threads(min(torch.get_num_threads(),4))
    device=torch.device("cpu")
    model=make_model("Lite",32)
    vae=SmallVAE().eval().requires_grad_(False)
    diffusion=create_diffusion("")
    batch=(torch.randn(1,4,3,32,32).clamp(-1,1),
           torch.randn(1,4,3,32,32).clamp(-1,1),
           torch.zeros(1,4,4),torch.zeros(1,4),
           torch.zeros(1,4,3,32,32),torch.ones(1,4))
    loss=training_loss(model,vae,diffusion,batch,device)
    loss.backward()
    assert torch.isfinite(loss)
    print("Synthetic forward/backward OK:",loss.item())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("smoke")
    s=sub.add_parser("prepare")
    s.add_argument("--shards",nargs="+",type=Path,default=[])
    s.add_argument("--data",type=Path,required=True)
    s.add_argument("--splits",type=Path,required=True)
    s.add_argument("--train-list",type=Path)
    s.add_argument("--test-list",type=Path)
    for cmd in ("train","rollout"):
        s=sub.add_parser(cmd)
        s.add_argument("--data",type=Path,required=True)
        s.add_argument("--splits",type=Path,required=True)
        s.add_argument("--out",type=Path,required=True)
        s.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
        s.add_argument("--seed",type=int,default=7)
        if cmd=="train":
            s.add_argument("--model",choices=MODELS,default="Lite")
            s.add_argument("--size",type=int,choices=[128,224],default=224)
            s.add_argument("--vae",default=DEFAULT_VAE)
            s.add_argument("--epochs",type=int,default=1)
            s.add_argument("--max-steps",type=int,default=100)
            s.add_argument("--save-every",type=int,default=100)
        else:
            s.add_argument("--checkpoint",type=Path,required=True)
            s.add_argument("--vae")
            s.add_argument("--frames",type=int,default=16)
            s.add_argument("--sample-steps",type=int,default=250)
            s.add_argument("--windows",type=int,default=3)
            s.add_argument("--stride",type=int,default=80)
    a=p.parse_args()
    if a.command=="prepare":
        prepare(a.shards,a.data,a.splits,a.train_list,a.test_list)
    elif a.command=="smoke":
        smoke()
    elif a.command=="train":
        if min(a.epochs,a.max_steps,a.save_every)<1:
            p.error("Positive training limits required")
        train(a)
    else:
        if not (1<=a.frames<=16 and 2<=a.sample_steps<=1000 and min(a.stride,a.windows)>=1):
            p.error("Invalid rollout settings")
        rollout(a)


if __name__=="__main__":
    main()
