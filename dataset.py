from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

import config
from geometry import project_frame, relative_action


def image_tensor(rgb):
    return torch.from_numpy(rgb.copy()).movedim(-1, -3).float().div_(255)


class FlightWindows(Dataset):
    """先按时间切训练和验证，再在各自区间内滑动取窗。"""
    def __init__(self, path, split, history=config.history_frames):
        with np.load(Path(path), allow_pickle=False) as data:
            self.rgb = data["rgb"]
            self.depth = data["depth"]
            self.pose = data["pose"]
            self.intrinsics = data["intrinsics"]
            times = data["times"]
            self.source = str(data["source"])
        self.history = history
        periods = np.diff(times)
        if len(periods) < 1 or np.any(periods <= 0):
            raise ValueError("Frame timestamps must increase strictly")
        self.max_gap = 1.8 * np.median(periods)
        cutoff = int(len(times)*0.8)
        lo, hi = {"train": (0, cutoff), "val": (cutoff, len(times)), "whole": (0, len(times))}[split]
        self.starts = [i for i in range(lo, hi-history)
                       if max(periods[i:i+history]) <= self.max_gap]
        if not self.starts:
            raise ValueError(f"No contiguous {split} windows in {path}")
        self.times = times

    def __len__(self):
        return len(self.starts)

    def conditions(self, start, target_pose):
        end = start + self.history
        last = end-1
        history = image_tensor(self.rgb[start:end])
        projection, mask = project_frame(self.rgb[last], self.depth[last], self.pose[last],
                                         target_pose, self.intrinsics)
        mask = torch.from_numpy(mask).unsqueeze(0)
        prior = torch.where(mask, image_tensor(projection), history[-1])
        return {"history": history, "prior": prior, "mask": mask.float(),
                "action": torch.from_numpy(relative_action(self.pose[last], target_pose))}

    def __getitem__(self, index):
        start = self.starts[index]
        future = start + self.history
        sample = self.conditions(start, self.pose[future])
        sample["target"] = image_tensor(self.rgb[future])
        return sample
