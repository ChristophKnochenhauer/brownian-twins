"""Fréchet inception distance of generated CIFAR-10 images.

The computation uses the ``clean-fid`` package. Its mode ``"legacy_tensorflow"`` reproduces the
original TensorFlow implementation of Heusel et al. (2017): the Inception network of 2015 with its
built-in bilinear resizing to 299 x 299 pixels. The mode ``"clean"`` uses the same network after a
bicubic resizing without aliasing (Parmar, Zhang, and Zhu, 2022). In both modes the reference
statistics are those of the 50 000 training images of CIFAR-10, computed in the same mode.

Example:
    uv run twins-fid results/1299582_cifar10_H0.9_K2/twin_sde1000_seed0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

MODES = ("legacy_tensorflow", "clean")
RESULT_FILE = "fid.json"


def inception_features(
    images: np.ndarray,
    mode: str = "legacy_tensorflow",
    device: str | torch.device | None = None,
    batch_size: int = 500,
) -> np.ndarray:
    """Return the Inception features of ``uint8`` images of shape ``(N, H, W, 3)``."""
    from cleanfid.features import build_feature_extractor
    from cleanfid.resize import build_resizer

    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError("Expected uint8 images of shape (N, H, W, 3).")
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}.")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    extractor = build_feature_extractor(mode, device, use_dataparallel=False)
    resize = build_resizer(mode)

    features = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            chunk = images[start : start + batch_size]
            # As in cleanfid.utils.ResizeDataset: floating point values in [0, 255], channels first.
            resized = np.stack([np.asarray(resize(image), dtype=np.float32) for image in chunk])
            batch = torch.from_numpy(resized).permute(0, 3, 1, 2).to(device)
            features.append(extractor(batch).cpu().numpy())
    return np.concatenate(features).astype(np.float64)


def fid_from_features(features: np.ndarray, mode: str, split: str = "train") -> float:
    """Return the FID of Inception features with respect to a split of CIFAR-10."""
    from cleanfid.features import get_reference_statistics
    from cleanfid.fid import frechet_distance

    ref_mu, ref_sigma = get_reference_statistics("cifar10", 32, mode=mode, split=split)
    mu, sigma = features.mean(axis=0), np.cov(features, rowvar=False)
    return float(frechet_distance(mu, sigma, ref_mu, ref_sigma))


def fid(images: np.ndarray, mode: str = "legacy_tensorflow", split: str = "train", **kwargs):
    """Return the FID of ``uint8`` images with respect to a split of CIFAR-10."""
    return fid_from_features(inception_features(images, mode=mode, **kwargs), mode, split)


def prepare(modes=MODES, splits=("train",)) -> None:
    """Download the Inception network and the reference statistics.

    Calling this once before several processes compute the FID at the same time avoids that they
    download the same files concurrently.
    """
    from cleanfid.features import build_feature_extractor, get_reference_statistics

    for mode in modes:
        build_feature_extractor(mode, torch.device("cpu"), use_dataparallel=False)
        for split in splits:
            get_reference_statistics("cifar10", 32, mode=mode, split=split)


def evaluate_directory(
    directory: str | Path,
    modes=("legacy_tensorflow",),
    split: str = "train",
    num: int | None = None,
    save: bool = False,
) -> dict:
    """Compute the FID of the samples in an output directory of ``twins-generate``.

    With ``save``, the result is stored as ``fid.json`` in the directory, and modes which are
    already stored there for the same samples are not computed again.
    """
    from twins.generate import load_samples

    directory = Path(directory)
    images, _ = load_samples(directory)
    images = images[:num] if num else images
    result = {"num_samples": len(images), "split": split, "fid": {}}
    path = directory / RESULT_FILE
    if save and path.exists():
        stored = json.loads(path.read_text())
        if stored.get("num_samples") == len(images) and stored.get("split") == split:
            result = stored
    for mode in modes:
        if mode not in result["fid"]:
            result["fid"][mode] = fid(images, mode=mode, split=split)
            if save:
                path.write_text(json.dumps(result, indent=2))
        description = f"{directory}: {len(images)} samples"
        print(f"{description}, FID ({mode}, {split}) = {result['fid'][mode]:.3f}", flush=True)
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("directories", nargs="*", help="output directories of twins-generate")
    parser.add_argument("--mode", nargs="+", choices=MODES, default=["legacy_tensorflow"])
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--num", type=int, default=None, help="use only the first samples")
    parser.add_argument("--save", action="store_true", help="store the result as fid.json")
    parser.add_argument("--prepare", action="store_true", help="only download the FID assets")
    args = parser.parse_args(argv)

    if args.prepare:
        prepare()
        print("Inception network and reference statistics are available.")
    for directory in args.directories:
        evaluate_directory(directory, args.mode, args.split, num=args.num, save=args.save)


if __name__ == "__main__":
    main()
