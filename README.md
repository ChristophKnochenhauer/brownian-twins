# Brownian Twins of Fractional Diffusion Models

Code for the numerical experiments of the paper

> Christoph Knochenhauer and Gabriel Nobis.
> *Brownian Twins of Fractional Diffusion Models.*
> [arXiv:2611.27802](https://arxiv.org/abs/2611.27802)

A generative fractional diffusion model (GFDM) augments the state $X$ of the forward process by
$K$ Ornstein–Uhlenbeck processes $Y$, and its sampler simulates the reverse-time equation of the
augmented state $(X, Y)$. The paper shows that such a model has a *Brownian twin*: a diffusion
model driven by Brownian motion for which the network of the GFDM model is a trained score
network. The network takes the statistic $\tilde x = X - \eta \cdot Y$ as its input, and along
the reverse-time process of the GFDM model this statistic solves the reverse-time equation of
the twin.

This repository takes the pretrained CIFAR-10 models of
[Nobis et al. (2024)](https://arxiv.org/abs/2310.17638) and samples from them in two ways with the
same network:

- the **augmented sampler** is the sampler of the
  [official GFDM implementation](https://github.com/GabrielNobis/gfdm);
- the **twin sampler** simulates the reverse-time equation of the Brownian twin. Its state has
  the dimension of an image, and the processes $Y$ are not simulated.

No network is trained or modified.

## Results

FID on CIFAR-10 from 50 000 generated images for $N$ steps, as in Table 1 of the paper. Lower is
better; a dash marks a configuration which was not run.

| Model | Sampler | SDE 100 | SDE 250 | SDE 500 | SDE 1000 | PF 100 | PF 250 | PF 500 | PF 1000 |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| $H=0.9$, $K=2$ | augmented | 96.25 | 12.67 | 3.75 | 3.69 | 294.94 | 142.14 | 47.33 | 12.22 |
| | twin | 7.70 | 3.77 | 3.66 | 3.69 | 6.28 | 5.85 | 5.69 | 5.71 |
| $H=0.7$, $K=2$ | augmented | 104.45 | 15.71 | 4.41 | 4.19 | – | – | – | 12.18 |
| | twin | 6.74 | 4.21 | 4.07 | 4.18 | 5.60 | 5.26 | 5.29 | 5.21 |
| Brownian, $K=0$ | Euler | 36.52 | 15.33 | 5.86 | 4.85 | 36.27 | 6.13 | 5.70 | 5.58 |
| | Euler, Tweedie | 54.01 | 19.16 | 6.33 | 4.89 | 5.41 | 5.61 | 5.61 | 5.79 |

SDE is the stochastic sampler, PF the probability flow. Every number stems from a single run.
The values of all 49 runs are in [`reference/`](reference).

## Setup

Requirements: Linux, an NVIDIA GPU for generating images, `git`, and
[`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ChristophKnochenhauer/brownian-twins.git
cd brownian-twins
scripts/setup.sh
```

The script

1. installs the Python environment (about 5 GB),
2. clones the GFDM code at commit `e600d43` into `external/gfdm`,
3. downloads the three pretrained models which are linked in the GFDM repository (2 GB),
4. runs the tests,
5. downloads the Inception network and the reference statistics for the FID, and
6. measures in a short run how long a full run takes on the first GPU.

It can be repeated at any time. The tests and the two scripts on the schedules need only the
first two steps and no GPU:

```bash
uv sync
git clone https://github.com/GabrielNobis/gfdm external/gfdm
git -C external/gfdm checkout e600d43
uv run pytest
```

## Usage

| Command | Purpose |
|---|---|
| `twins-generate` | generate images with one of the two samplers, optionally with their FID |
| `twins-fid` | compute the FID of generated images |
| `twins-summary` | table of all runs: progress, FID, and difference of paired runs |
| `twins-pairs` | statistics of the difference between the images of paired runs |

Every command explains its options with `--help`. The following lines generate 500 images with
100 steps of each sampler from the same noise and compare them:

```bash
uv run twins-generate --run-id 1299582 --hurst 0.9 --num-aug 2 --version v5 \
    --sampler augmented --steps 100 --n-samples 500
uv run twins-generate --run-id 1299582 --hurst 0.9 --num-aug 2 --version v5 \
    --sampler twin --coupled --steps 100 --n-samples 500
uv run twins-pairs results
```

The three models are selected by the following arguments.

| Model | `--run-id` | `--hurst` | `--num-aug` | `--version` |
|---|---|---|---|---|
| $H=0.9$, $K=2$ | `1299582` | `0.9` | `2` | `v5` |
| $H=0.7$, $K=2$ | `1299581` | `0.7` | `2` | `v5` |
| Brownian baseline, $K=0$ | `1299543` | `0.5` | `0` | `v4` |

The remaining options of `twins-generate` are

- `--sampler augmented` or `--sampler twin`;
- `--mode sde` for the stochastic sampler (default) or `--mode ode` for the probability flow;
- `--steps`, the number $N$ of steps, and `--n-samples`, the number of images;
- `--coupled`: the twin sampler draws its random numbers in the order of the augmented sampler,
  so that two runs with the same seed use the same class labels and the same noise;
- `--denoise`: the last step of the twin sampler is replaced by Tweedie's formula;
- `--fid legacy_tensorflow clean`: compute the FID at the end.

For the baseline, the two samplers coincide, and `--sampler twin --num-aug 0` gives access to
`--denoise`.

A run writes one file per batch to `results/<model>/<sampler>_<mode><steps>_seed<seed>/` and
continues from the last finished batch when the command is repeated.

In Python, the twin sampler is used as follows.

```python
import torch

from twins.gfdm import load_diffusion, load_score_model, run_dir
from twins.sampler import TwinEulerMaruyama

dif = load_diffusion(hurst=0.9, num_aug=2, device="cuda")
network = load_score_model(run_dir(1299582, 0.9, 2), "v5", device="cuda")
sampler = TwinEulerMaruyama(network, dif)

labels = torch.randint(10, (64,), device="cuda")
images = sampler.sample(64, steps=250, device="cuda", args=[labels])  # pixel scale [-1, 1]
```

## The twin sampler

With the forward coefficients $\mu$ and $g$ of the GFDM model and $t = T - s$, the twin sampler
is the Euler–Maruyama scheme for

```math
\mathrm{d}\tilde x_s = \bigl(-\mu(t)\,\tilde x_s + c(t)^2\theta_t^2\, s_\theta(t, \tilde x_s)\bigr)\,\mathrm{d}s + c(t)\,\theta_t\,\mathrm{d}\beta_s,
\qquad
s_\theta(t, \tilde x) = -\frac{\varepsilon_\theta(t, \tilde x)}{c(t)\sqrt{v_B(t)}},
```

where $\varepsilon_\theta$ is the pretrained network; this is equation (6.1) of the paper. The
probability flow omits the noise and halves the score term. All coefficients are computed from
the quantities of the GFDM implementation in [`src/twins/schedule.py`](src/twins/schedule.py),
and the sampler is in [`src/twins/sampler.py`](src/twins/sampler.py). The code uses the following
names.

| Paper | Code | Meaning |
|---|---|---|
| $\tilde x$ | `u` | state of the twin, the statistic $X - \eta \cdot Y$ |
| $\eta_t$ | `alpha` | regression coefficients of $X_t$ on $Y_t$ |
| $c(t)$ | `mean_scale` | factor in front of the data |
| $c(t)^2 v_B(t)$ | `zeta**2` | conditional variance of $\tilde x_t$ given the data |
| $\sqrt{v_B(t)}$ | `zeta / mean_scale` | noise level in units of the data |
| $c(t) \theta_t$ | `lam` | diffusion coefficient of the twin |
| $\mu(t)$, $g(t)$ | `mu`, `g` | coefficients of the forward process |
| $t_{\min}$ | `eps` | smallest time of the grid |
| $N$ | `steps` | number of steps |

## Reproducing the paper

The values reported in the paper are stored in [`reference/`](reference), so that the first
command works without any run. The images themselves are not part of the repository; the commands
which need them read the output of the runs in `results/`.

| In the paper | Command | Needs |
|---|---|---|
| Table 1, Figure 1, differences of paired images in Section 6 | `uv run python scripts/fid_table.py` | nothing |
| Figure 2 | `uv run python scripts/sample_figure.py` | images of four runs |
| Figure 3 | `uv run python scripts/schedule_figure.py` | GFDM code |
| Noise levels in Section 6, last step of the samplers in Appendix C | `uv run python scripts/schedule_numbers.py` | GFDM code |
| Quantiles and correlations of the differences of paired images | `uv run twins-pairs results` | images of all paired runs |
| GPU hours in Appendix C | `uv run python scripts/gpu_hours.py` | nothing |

`scripts/fid_table.py` and `scripts/gpu_hours.py` read the files in `reference/` by default and
accept another table or another directory of logs as their argument.

### Generating the images

The runs of the paper are listed in [`plans/`](plans). Every line of a plan holds the arguments
of one call of `twins-generate`; each run generates 50 000 images in batches of 500 with seed 0.

```bash
scripts/run_plan.sh plans/sde1000.txt 0 1
```

The numbers at the end are the GPUs. The runs of the plan are distributed over them in turn, the
processes continue in the background when the terminal is closed, and the FID of every run is
computed at its end.

| Plan | Runs | Content | GPU hours |
|---|--:|---|--:|
| `plans/sde1000.txt` | 5 | 1000 steps of the stochastic samplers: both samplers for both fractional models, and the baseline | 40 |
| `plans/ode1000.txt` | 5 | the same for the probability flows | 40 |
| `plans/steps.txt` | 18 | 500, 250, and 100 steps for $H=0.9$ and the baseline | 40 |
| `plans/steps_h07.txt` | 9 | 500, 250, and 100 steps for $H=0.7$ | 26 |
| `plans/denoise.txt` | 9 | the baseline with Tweedie's formula in the last step, and the twin for $H=0.9$ as a control | 28 |
| `plans/convergence.txt` | 3 | the baseline with 2000 steps of the stochastic sampler, and with Tweedie's formula for 1000 steps of the probability flow | 39 |

The GPU hours were measured on NVIDIA RTX 6000 Ada GPUs; a run with 1000 steps takes about eight
hours. Start a plan only when the previous one has finished, since otherwise two runs share a
GPU.

```bash
tail -f logs/sde1000_gpu*.log       # output of the runs
uv run twins-summary results        # table of all runs, also written to results/summary.csv
scripts/stop.sh                     # stop all runs
```

After an interruption, the same call of `scripts/run_plan.sh` continues with the first unfinished
batch. When a plan has finished, every log ends with `all jobs done`, and failed runs are marked
with `!!!`. The new table can then be compared with the one of the paper:

```bash
uv run python scripts/fid_table.py results/summary.csv
```

### Reproducibility

The class labels of a run and the coupling of the two samplers depend only on the seed. The noise
is drawn on the GPU. Repeating a run on the same GPU reproduced its images exactly in our check
on an NVIDIA RTX 3090, but PyTorch does not guarantee the same random numbers on different GPU
models: for the same seed, the RTX 3090 gave other images than the NVIDIA RTX 6000 Ada GPUs on
which the runs of the paper were made. On other hardware, a run therefore yields other samples of
the same model. Its FID agrees with the reference only up to the variation between runs, and the
statistics of paired runs change accordingly.

### Reference values

| File | Content |
|---|---|
| `reference/summary.csv` | output of `twins-summary` for the 49 runs: FID in both variants and the root mean squared difference from the paired run of the augmented sampler |
| `reference/pairs.csv` | output of `twins-pairs` for all pairs of runs which share their noise; the columns are described in [`src/twins/pairs.py`](src/twins/pairs.py) |
| `reference/<model>/<run>/config.json` | arguments of the run |
| `reference/<model>/<run>/fid.json` | FID of the run in both variants |
| `reference/logs/` | logs of the runs with the time of every batch |

The column `legacy_tensorflow` is the FID of Heusel et al. (2017) which is reported in the paper.
It is computed with the package [clean-fid](https://github.com/GaParmar/clean-fid) in the mode
which reproduces the original TensorFlow implementation, with the 50 000 training images of
CIFAR-10 as the reference. The column `clean` is the variant of Parmar, Zhang, and Zhu (2022).
The column `rmse` of the summary is on the scale $[-1, 1]$ of the pixels; one grey level is
$1/127.5$ on this scale. All values in `pairs.csv` are in grey levels.

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

The tests in `tests/test_twin_sampler.py` compare the twin sampler with the sampler of the GFDM
implementation for Gaussian data, where the exact score replaces the network. Among other things,
they check that the two stochastic samplers follow the same paths up to the discretization error
when they are driven by the same noise. They need the GFDM code, but neither a pretrained model
nor a GPU.

## Citation

```bibtex
@article{knochenhauer2026brownian,
  title   = {Brownian Twins of Fractional Diffusion Models},
  author  = {Knochenhauer, Christoph and Nobis, Gabriel},
  journal = {arXiv preprint arXiv:2611.27802},
  year    = {2026}
}
```

## License and acknowledgements

The code in this repository is released under the [MIT License](LICENSE). It builds on the
implementation and the pretrained models of

> Gabriel Nobis et al. *Generative Fractional Diffusion Models.* Advances in Neural Information
> Processing Systems 37, 2024. [Code](https://github.com/GabrielNobis/gfdm)

which are not part of this repository and are downloaded by `scripts/setup.sh`.
