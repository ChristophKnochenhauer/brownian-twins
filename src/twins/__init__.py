"""Samplers and evaluation code for the Brownian twins of pretrained GFDM models.

The modules are

- :mod:`twins.schedule`: the coefficients of the Brownian twin of a GFDM forward process,
- :mod:`twins.sampler`: the Euler-Maruyama sampler of the twin,
- :mod:`twins.gfdm`: access to the official GFDM implementation and its pretrained models,
- :mod:`twins.generate`: generation of images with either sampler,
- :mod:`twins.fid`: the Fréchet inception distance of the generated images,
- :mod:`twins.summary` and :mod:`twins.pairs`: tables of the runs and of their differences.
"""
