"""AirVLN trajectory preparation, multi-goal samples and geometry conditioning."""
import pickle
import shutil
import tarfile
from functools import lru_cache
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from ffp import SceneProjection

CONTEXT = 4
HORIZON = 16
LOW = np.array([-2.5, -4., -3.])
HIGH = np.array([5., 4., 3.])


def prepare(shards, root, splits, train_list=None, test_list=None):
    """Extract only regular JPEGs and trajectory metadata from trusted archives."""
    root, splits = Path(root).resolve(), Path(splits).resolve()
    root.mkdir(parents=True, exist_ok=True)
    splits.mkdir(parents=True, exist_ok=True)
    if (splits / "train.txt").exists() or (splits / "test.txt").exists():
        raise FileExistsError("Choose a new split directory")
    for archive in shards:
        with tarfile.open(archive, "r:*") as tar:
            for member in tar:
                p = PurePosixPath(member.name)
                if p.is_absolute() or ".." in p.parts or "\\" in member.name:
                    raise ValueError(f"Unsafe archive member: {member.name}")
                if not member.isfile() or len(p.parts) < 2:
                    continue
                if p.name != "traj_data.pkl" and p.suffix.lower() != ".jpg":
                    continue
                folder = root / p.parent.name
                if folder.is_symlink() or folder.resolve().parent != root:
                    raise ValueError(f"Unsafe destination: {folder}")
                folder.mkdir(exist_ok=True)
                dest = folder / p.name
                if dest.is_symlink():
                    raise ValueError(f"Unsafe destination: {dest}")
                with tar.extractfile(member) as src, dest.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
    tracks = {p.parent.name: len(list(p.parent.glob("*.jpg")))
              for p in root.glob("*/traj_data.pkl")}
    if (train_list is None) != (test_list is None):
        raise ValueError("Provide both manifests or neither")
    if train_list is not None:
        def available(path):
            return sorted({x.strip() for x in Path(path).read_text(encoding="utf-8").splitlines()
                           if x.strip() in tracks})
        train, test = available(train_list), available(test_list)
        protocol = "user_manifest_subset"
    else:
        names = sorted(tracks, key=lambda n: (-tracks[n], n))
        if len(names) < 2:
            raise ValueError("At least two trajectories are needed")
        count = max(1, min(len(names)-1, int(.8*len(names))))
        train, test = names[:count], names[count:]
        protocol = "local_trajectory_holdout"
    if not train or not test or set(train) & set(test):
        raise ValueError("Empty or overlapping splits")
    for name, values in (("train", train), ("test", test)):
        (splits / f"{name}.txt").write_text("\n".join(values)+"\n", encoding="utf-8")
        print(name, len(values), "tracks", sum(tracks[n] for n in values), "JPEGs")
    (splits / "protocol.txt").write_text(protocol+"\n", encoding="utf-8")
    print("Protocol:", protocol)


@lru_cache(maxsize=1)
def metadata(folder):
    # Pickle is unsafe for untrusted inputs; use official archives only.
    with (folder / "traj_data.pkl").open("rb") as f:
        raw = pickle.load(f)
    n = len(raw["depth"])
    result = dict(depth=raw["depth"], pose=np.asarray(raw["pose"]),
                  point=np.asarray(raw["point"]), yaw=np.asarray(raw["yaw"]).reshape(-1),
                  K=np.asarray(raw["K"]), images=raw.get("images", np.arange(n)))
    if result["pose"].shape != (n,4,4) or result["point"].shape != (n,3) or len(result["yaw"]) != n:
        raise ValueError(f"Invalid pose/point/yaw: {folder}")
    return result


def rgb(folder, track, i):
    name = str(track["images"][i])
    if Path(name).name != name or "/" in name or "\\" in name:
        raise ValueError("Invalid image name")
    path = folder / (name + ".jpg")
    if not path.is_file():
        path = folder / f"{i}.jpg"
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def pixels(array, size):
    """Center crop to 4:3, then resize; this is a local implementation."""
    im = Image.fromarray(array)
    w, h = im.size
    # Match the common 4:3 landscape field of view without stretching before projection.
    cw, ch = min(w, round(h*4/3)), min(h, round(w*3/4))
    im = ImageOps.fit(im, (cw, ch), method=Image.Resampling.BILINEAR)
    im = im.resize((size, size), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(im).copy()).permute(2,0,1).float().div(127.5).sub(1)


def actions(track, anchor, targets):
    """Relative translation in initial yaw-local frame; normalized xyz + wrapped yaw."""
    targets = np.asarray(targets)
    yaw = track["yaw"][anchor]
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    pos = (track["point"][targets] - track["point"][anchor]) @ rot / 3.30
    xyz = 2*(pos-LOW)/(HIGH-LOW)-1
    angle = (track["yaw"][targets]-yaw+np.pi)%(2*np.pi)-np.pi
    return np.concatenate((xyz, angle[...,None]), axis=-1).astype(np.float32)


class AirVLN(Dataset):
    def __init__(self, root, manifest, size=224, goals=4, training=True, stride=80):
        self.size, self.goals, self.training = size, goals, training
        self.index = []
        root = Path(root).resolve()
        for name in Path(manifest).read_text(encoding="utf-8").splitlines():
            name = name.strip()
            if not name:
                continue
            folder = root / name
            if folder.resolve().parent != root:
                raise ValueError(f"Invalid track name: {name}")
            track = metadata(folder)
            for anchor in range(CONTEXT-1, len(track["depth"])-HORIZON, 1 if training else stride):
                self.index.append((folder, anchor))
        metadata.cache_clear()
        if not self.index:
            raise ValueError("No valid windows (need at least 20 frames per track)")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        folder, anchor = self.index[index]
        track = metadata(folder)
        hist_ids = np.arange(anchor-CONTEXT+1, anchor+1)
        if self.training:
            offsets = np.random.randint(max(-64,-anchor), min(64,len(track["depth"])-anchor-1)+1,
                                        size=self.goals)
            targets = anchor + offsets
        else:
            targets = np.arange(anchor+1, anchor+HORIZON+1)
            offsets = targets-anchor
        colors = np.stack([rgb(folder, track, i) for i in hist_ids])
        depth = np.asarray(track["depth"][hist_ids])
        if colors.shape[:3] != depth.shape:
            raise ValueError(f"RGB/depth size mismatch: {folder}")
        k = track["K"]
        scene = SceneProjection(colors, depth, track["pose"][hist_ids],
                                (k[0,0], k[1,1], k[0,2], k[1,2]))
        hist = torch.stack([pixels(im, self.size) for im in colors])
        truth = torch.stack([pixels(rgb(folder,track,i),self.size) for i in targets])
        projections, coverage = [], []
        for i in targets:
            image, mask = scene.render(track["pose"][i])
            projections.append(pixels(image,self.size))
            coverage.append(mask.mean())
        action = actions(track, anchor, targets)
        if not self.training:
            # Original rollout convention: difference consecutive normalized
            # waypoints relative to the INITIAL anchor, with leading zero.
            action = np.diff(action, axis=0, prepend=np.zeros((1,4),np.float32))
        return hist, truth, torch.from_numpy(action), torch.from_numpy((offsets/128).astype(np.float32)), torch.stack(projections), torch.tensor(coverage)
