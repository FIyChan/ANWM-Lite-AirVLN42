"""Frozen VAE interface, including an explicit small offline pretraining option."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class SmallVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(3, 32, 4, 2, 1), nn.SiLU(),
                                     nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(),
                                     nn.Conv2d(64, 96, 4, 2, 1), nn.SiLU(),
                                     nn.Conv2d(96, 8, 3, padding=1))
        self.decoder = nn.Sequential(nn.Conv2d(4, 96, 3, padding=1), nn.SiLU(),
                                     nn.ConvTranspose2d(96, 64, 4, 2, 1), nn.SiLU(),
                                     nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(),
                                     nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Tanh())
        self.register_buffer("scale", torch.ones(()))

    def posterior(self, x):
        mean, logvar = self.encoder(x).chunk(2, 1)
        logvar = logvar.clamp(-12, 8)
        sample = mean + torch.randn_like(mean) * (0.5 * logvar).exp()
        return mean, logvar, sample

    def encode_latent(self, x):
        return self.posterior(x)[2] * self.scale

    def decode_latent(self, z):
        return self.decoder(z / self.scale)


class StableVAE(nn.Module):
    def __init__(self, source):
        super().__init__()
        from diffusers import AutoencoderKL
        self.vae = AutoencoderKL.from_pretrained(source)

    def encode_latent(self, x):
        return self.vae.encode(x).latent_dist.sample() * 0.18215

    def decode_latent(self, z):
        return self.vae.decode(z / 0.18215).sample


def load_codec(source, device):
    if Path(source).is_file():
        model = SmallVAE()
        model.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
    else:
        model = StableVAE(source)
    return model.to(device).eval().requires_grad_(False)


def pretrain(images, out, epochs, device):
    model = SmallVAE().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    for epoch in range(epochs):
        for ix in torch.randperm(len(images)).split(16):
            x = images[ix].to(device)
            mean, logvar, z = model.posterior(x)
            kl = 0.5 * (mean.square() + logvar.exp() - logvar - 1).mean()
            loss = F.l1_loss(model.decoder(z), x) + 0.001 * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
        print("VAE epoch", epoch+1, "last minibatch loss", round(loss.item(), 4), flush=True)
    with torch.no_grad():
        total = count = 0
        for x in images.split(16):
            z = model.posterior(x.to(device))[2]
            total += z.square().sum().item()
            count += z.numel()
        model.scale.fill_((total/count)**-0.5)
    temp = out.with_suffix(".tmp")
    torch.save(model.state_dict(), temp)
    temp.replace(out)
