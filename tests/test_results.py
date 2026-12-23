"""Tests of the handling of generated samples, which need neither a GPU nor the GFDM code."""

import json

import numpy as np
import torch

from twins.generate import batch_seed, draw_labels, load_samples, to_uint8
from twins.summary import collect, format_table


def write_run(directory, seed, n_samples=20, written=20, bs=10, offset=0, **config):
    directory.mkdir(parents=True)
    settings = {"sampler": "augmented", "coupled": False, "mode": "sde", "steps": 5}
    settings.update(config, seed=seed, n_samples=n_samples)
    (directory / "config.json").write_text(json.dumps(settings))
    rng = np.random.default_rng(seed)
    for batch in range(written // bs):
        images = rng.integers(0, 200, size=(bs, 4, 4, 3), dtype=np.uint8) + offset
        labels = draw_labels(seed, batch, bs).numpy()
        np.savez(
            directory / f"shard_{batch:05d}.npz", images=images.astype(np.uint8), labels=labels
        )


def test_to_uint8_clamps_and_rounds():
    x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 3.0]).reshape(1, 1, 1, 5).repeat(1, 3, 1, 1)
    images = to_uint8(x)
    assert images.shape == (1, 1, 5, 3)
    assert images.dtype == np.uint8
    assert images[0, 0, :, 0].tolist() == [0, 0, 128, 255, 255]


def test_batch_seeds_are_distinct_and_labels_reproducible():
    seeds = {batch_seed(seed, batch) for seed in range(3) for batch in range(100)}
    assert len(seeds) == 300
    assert torch.equal(draw_labels(0, 3, 50), draw_labels(0, 3, 50))
    assert not torch.equal(draw_labels(0, 3, 50), draw_labels(0, 4, 50))


def test_load_samples_concatenates_shards(tmp_path):
    write_run(tmp_path / "run", seed=1)
    (tmp_path / "run" / "partial_00002.npz").write_bytes(b"incomplete")
    images, labels = load_samples(tmp_path / "run")
    assert images.shape == (20, 4, 4, 3)
    assert labels.shape == (20,)


def test_summary_reports_progress_fid_and_pairwise_difference(tmp_path):
    model = tmp_path / "1_cifar10_H0.9_K2"
    write_run(model / "augmented_sde5_seed0", seed=0)
    write_run(model / "twin_coupled_sde5_seed0", seed=0, offset=2, sampler="twin", coupled=True)
    write_run(
        model / "twin_coupled_ode5_seed0",
        seed=0,
        n_samples=40,
        sampler="twin",
        coupled=True,
        mode="ode",
    )
    write_run(
        model / "twin_coupled_sde5_denoise_seed0",
        seed=0,
        offset=4,
        sampler="twin",
        coupled=True,
        denoise=True,
    )
    fid = {"num_samples": 20, "split": "train", "fid": {"legacy_tensorflow": 3.5}}
    (model / "augmented_sde5_seed0" / "fid.json").write_text(json.dumps(fid))

    rows = {(row["sampler"], row["mode"]): row for row in collect(tmp_path)}
    assert rows["augmented", "sde"]["legacy_tensorflow"] == 3.5
    assert rows["augmented", "sde"]["samples"] == 20
    # The coupled twin run differs from its counterpart by two grey levels in every pixel.
    assert abs(rows["twin_coupled", "sde"]["rmse"] - 2 / 127.5) < 1e-6
    # A run with a denoising step is compared with the same counterpart.
    assert abs(rows["twin_coupled_denoise", "sde"]["rmse"] - 4 / 127.5) < 1e-6
    # The ODE run has no counterpart and is not complete.
    assert "rmse" not in rows["twin_coupled", "ode"]
    assert rows["twin_coupled", "ode"]["samples"] == 20
    assert "augmented" in format_table(list(rows.values()))
