"""Datasets and loaders.

Every dataset returns images in [-1, 1] and provides three disjoint splits:
train (optimisation), val (monitoring only) and test (reported numbers).
The original code monitored on the test set; that is fixed here.

Supported:
  cifar10  32x32   torchvision; train 50k -> 45k train / 5k val; test 10k
  stl10    96x96   torchvision; 'train+unlabeled' -> train/val; test 8k
  celeba   64/128  torchvision CelebA (aligned), official train/valid/test
  div2k    patches DIV2K_train_HR random crops (train), DIV2K_valid_HR centre
                   crops (val), Kodak-24 full images (test, tiled at eval time)
  folder   any     <data_dir>/{train,val,test}/**/*.png|jpg
  fake     any     random tensors, for smoke tests only
"""
from __future__ import annotations

import glob
import os
from typing import Tuple

import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from .config import Config

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".PNG", ".JPG", ".JPEG")
_NORM = transforms.Normalize([0.5] * 3, [0.5] * 3)


def _to_tensor_norm():
    return [transforms.ToTensor(), _NORM]


class _Unlabelled(Dataset):
    """Wraps a dataset so every item is (image, label) with label=-1 if absent."""

    def __init__(self, base: Dataset) -> None:
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i):
        item = self.base[i]
        if isinstance(item, (tuple, list)):
            x, y = item[0], item[1] if len(item) > 1 else -1
            if not isinstance(y, int):
                y = int(y) if torch.is_tensor(y) and y.numel() == 1 else -1
            return x, y
        return item, -1


class ImageFiles(Dataset):
    def __init__(self, root: str, transform) -> None:
        self.files = sorted(f for f in glob.glob(os.path.join(root, "**", "*"), recursive=True)
                            if f.endswith(IMG_EXT))
        if not self.files:
            raise FileNotFoundError(f"No images found under {root}")
        self.transform = transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(self.files[i]).convert("RGB")
        return self.transform(img), -1


class FakeImages(Dataset):
    def __init__(self, n: int, size: int, seed: int) -> None:
        g = torch.Generator().manual_seed(seed)
        self.x = torch.rand(n, 3, size, size, generator=g) * 2 - 1
        self.y = torch.randint(0, 10, (n,), generator=g)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], int(self.y[i])


def _split(ds: Dataset, val_fraction: float, seed: int) -> Tuple[Subset, Subset]:
    n = len(ds)
    n_val = int(round(n * val_fraction))
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    return Subset(ds, perm[n_val:]), Subset(ds, perm[:n_val])


def build_datasets(cfg: Config) -> Tuple[Dataset, Dataset, Dataset]:
    s, root = cfg.image_size, cfg.data_dir
    name = cfg.dataset.lower()

    if name == "fake":
        full = FakeImages(256, s, 0)
        tr, va = _split(full, 0.25, cfg.split_seed)
        return tr, va, FakeImages(64, s, 1)

    if name == "cifar10":
        assert s == 32, "CIFAR-10 is 32x32"
        tf = transforms.Compose(_to_tensor_norm())
        full = datasets.CIFAR10(root, train=True, download=True, transform=tf)
        test = datasets.CIFAR10(root, train=False, download=True, transform=tf)
        tr, va = _split(full, cfg.val_fraction, cfg.split_seed)
        return tr, va, test

    if name == "stl10":
        tf = transforms.Compose(([transforms.Resize(s)] if s != 96 else []) + _to_tensor_norm())
        full = _Unlabelled(datasets.STL10(root, split="train+unlabeled", download=True, transform=tf))
        test = _Unlabelled(datasets.STL10(root, split="test", download=True, transform=tf))
        tr, va = _split(full, cfg.val_fraction, cfg.split_seed)
        return tr, va, test

    if name == "celeba":
        # Standard aligned-CelebA preprocessing: centre crop 140, resize.
        tf = transforms.Compose([transforms.CenterCrop(140), transforms.Resize(s)] + _to_tensor_norm())
        mk = lambda sp: _Unlabelled(datasets.CelebA(root, split=sp, target_type="attr",
                                                    download=False, transform=tf))
        return mk("train"), mk("valid"), mk("test")

    if name == "div2k":
        train_tf = transforms.Compose([transforms.RandomCrop(s), transforms.RandomHorizontalFlip()]
                                      + _to_tensor_norm())
        val_tf = transforms.Compose([transforms.CenterCrop(s)] + _to_tensor_norm())
        tr = ImageFiles(os.path.join(root, "DIV2K_train_HR"), train_tf)
        va = ImageFiles(os.path.join(root, "DIV2K_valid_HR"), val_tf)
        # Kodak images are returned whole; evaluation tiles them (see evaluate.py).
        te = ImageFiles(os.path.join(root, "kodak"), transforms.Compose(_to_tensor_norm()))
        return tr, va, te

    if name == "folder":
        tf = transforms.Compose([transforms.Resize(s), transforms.CenterCrop(s)] + _to_tensor_norm())
        return tuple(ImageFiles(os.path.join(root, sp), tf) for sp in ("train", "val", "test"))

    raise ValueError(f"Unknown dataset {cfg.dataset}")


def build_loaders(cfg: Config):
    tr, va, te = build_datasets(cfg)
    if cfg.train_repeats > 1:
        tr = ConcatDataset([tr] * cfg.train_repeats)
    kw = dict(num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available(),
              persistent_workers=cfg.num_workers > 0)
    g = torch.Generator().manual_seed(cfg.seed)
    train = DataLoader(tr, batch_size=cfg.batch_size, shuffle=True, drop_last=True,
                       generator=g, **kw)
    val = DataLoader(va, batch_size=cfg.eval_batch_size, shuffle=False, **kw)
    # Full-size test images (Kodak) have varying shapes: batch size 1.
    test_bs = 1 if cfg.dataset == "div2k" else cfg.eval_batch_size
    test = DataLoader(te, batch_size=test_bs, shuffle=False, **kw)
    return train, val, test
