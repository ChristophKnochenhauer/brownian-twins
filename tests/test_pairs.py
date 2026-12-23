"""Tests of the statistics of paired runs, which need neither a GPU nor the GFDM code."""

import json

import numpy as np
import pytest

from twins.pairs import collect, correlation, find_pairs, format_table, pair_statistics

TWIN = {"sampler": "twin", "coupled": True}
DENOISED = {"sampler": "twin", "coupled": True, "denoise": True}


def write_run(root, name, images, labels, bs=10, **config):
    directory = root / "model" / name
    directory.mkdir(parents=True)
    settings = {"sampler": "augmented", "coupled": False, "mode": "sde", "steps": 5, "seed": 0}
    settings.update(config)
    (directory / "config.json").write_text(json.dumps(settings))
    for batch in range(len(images) // bs):
        part = slice(batch * bs, (batch + 1) * bs)
        np.savez(directory / f"shard_{batch:05d}.npz", images=images[part], labels=labels[part])
    return directory


def test_correlation_of_linear_and_constant_arrays():
    a = np.arange(100).reshape(10, 10)
    assert correlation(a, 2 * a + 3) == pytest.approx(1.0)
    assert correlation(a, -a) == pytest.approx(-1.0)
    assert np.isnan(correlation(a, np.ones_like(a)))


def test_statistics_of_a_constant_shift():
    rng = np.random.default_rng(0)
    second = rng.integers(0, 200, size=(50, 8, 8, 3), dtype=np.uint8)
    first = second + np.uint8(2)
    first[0] += np.uint8(10)
    stats = pair_statistics(first, second)
    per_image = np.array([12.0] + [2.0] * 49)
    assert stats["rms"] == pytest.approx(np.sqrt(np.mean(per_image**2)))
    assert stats["median"] == pytest.approx(2.0)
    assert stats["max"] == pytest.approx(12.0)
    assert stats["above"] == 1


def test_differences_do_not_wrap_around():
    first = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    second = np.full((2, 4, 4, 3), 255, dtype=np.uint8)
    assert pair_statistics(first, second)["rms"] == pytest.approx(255.0)


def test_correlations_distinguish_white_noise_from_smooth_differences():
    rng = np.random.default_rng(1)
    second = rng.integers(64, 192, size=(200, 16, 16, 3), dtype=np.uint8)
    white = rng.integers(-20, 21, size=second.shape)
    stats = pair_statistics((second + white).astype(np.uint8), second)
    assert abs(stats["corr_h"]) < 0.02
    assert abs(stats["corr_v"]) < 0.02
    assert abs(stats["corr_image"]) < 0.02

    smooth = np.broadcast_to(rng.integers(-20, 21, size=(200, 1, 1, 1)), second.shape)
    stats = pair_statistics((second + smooth).astype(np.uint8), second)
    assert stats["corr_h"] == pytest.approx(1.0)
    assert stats["corr_v"] == pytest.approx(1.0)


def test_pairs_are_found_and_summarized(tmp_path):
    rng = np.random.default_rng(2)
    images = rng.integers(0, 200, size=(20, 4, 4, 3), dtype=np.uint8)
    labels = rng.integers(0, 10, size=20)
    write_run(tmp_path, "augmented_sde5_seed0", images, labels)
    write_run(tmp_path, "twin_coupled_sde5_seed0", images + np.uint8(1), labels, **TWIN)
    write_run(tmp_path, "twin_coupled_sde5_denoise_seed0", images + np.uint8(3), labels, **DENOISED)
    # Not comparable: independent noise, another number of steps, and an unfinished run.
    write_run(tmp_path, "twin_sde5_seed0", images, labels, sampler="twin")
    write_run(tmp_path, "twin_coupled_sde7_seed0", images, labels, steps=7, **TWIN)
    write_run(tmp_path, "augmented_ode5_seed0", images, labels, mode="ode")
    write_run(tmp_path, "twin_coupled_ode5_seed0", images[:10], labels[:10], mode="ode", **TWIN)

    names = [(first.name, second.name) for first, second in find_pairs(tmp_path)]
    assert names == [
        ("augmented_ode5_seed0", "twin_coupled_ode5_seed0"),
        ("augmented_sde5_seed0", "twin_coupled_sde5_seed0"),
        ("augmented_sde5_seed0", "twin_coupled_sde5_denoise_seed0"),
        ("twin_coupled_sde5_seed0", "twin_coupled_sde5_denoise_seed0"),
    ]

    rows = collect(tmp_path)
    assert [row["rms"] for row in rows] == pytest.approx([1.0, 3.0, 2.0])
    assert all(row["samples"] == 20 for row in rows)
    assert "twin_coupled_sde5_denoise_seed0" in format_table(rows)


def test_different_labels_are_an_error(tmp_path):
    images = np.zeros((10, 4, 4, 3), dtype=np.uint8)
    write_run(tmp_path, "augmented_sde5_seed0", images, np.zeros(10, dtype=np.int64))
    write_run(tmp_path, "twin_coupled_sde5_seed0", images, np.ones(10, dtype=np.int64), **TWIN)
    with pytest.raises(ValueError, match="different class labels"):
        collect(tmp_path)
