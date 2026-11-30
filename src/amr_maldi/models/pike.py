"""PIKE-style Gaussian process classifier on binned spectra.

PIKE (Weis et al. 2020) compares spectra through heat diffusion of their peaks. On a
regular bin grid, the PIKE kernel with diffusion time t equals a linear kernel between
spectra smoothed with a Gaussian of variance 2t (in bins^2). We smooth, L2-normalise
(cosine-type kernel), and fit a GP classifier with a scaled linear kernel.
Why: diffusion makes the similarity robust to small m/z shifts between instruments,
directly relevant to cross-hospital generalisation (RQ-c). All steps are fitted on
training data only; hyperparameters (t, amplitude) are tuned, not optimised on data.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import ConstantKernel, DotProduct
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer


class HeatSmoother(TransformerMixin, BaseEstimator):
    """Gaussian smoothing along the m/z axis with variance 2*t (bins^2). Stateless."""

    def __init__(self, t: float = 4.0):
        self.t = t

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        sigma = float(np.sqrt(2.0 * self.t))
        return gaussian_filter1d(np.asarray(X, dtype=np.float64), sigma, axis=1, mode="constant")


def build_pike_gp(t: float = 4.0, amplitude: float = 100.0, random_state: int = 0):
    kernel = ConstantKernel(amplitude, "fixed") * DotProduct(sigma_0=0.0, sigma_0_bounds="fixed")
    gp = GaussianProcessClassifier(kernel=kernel, optimizer=None, random_state=random_state)
    return make_pipeline(HeatSmoother(t), Normalizer(), gp)
