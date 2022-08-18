"""Extract principal FFT components for features generation"""

# Module imports
import torch
import numpy as np


class PrincipalFFT:
    """Extract principal FFT components for features generation"""
    def __init__(self, n_components, use_torch=True):
        self.n_components = n_components
        self.original_size = 0
        self.idx = None
        self.use_torch = use_torch

    def fit(self, X):
        """Fit data (find the n top components of the FFT)"""

        # Selects the correct library
        lib = torch if self.use_torch else np

        # Extracts N components from the Fourier Transformation
        Xfft = lib.fft.rfft(X)
        Xabs = lib.abs(Xfft)
        Xmax = Xabs.max(axis=0)
        self.original_size = len(X[0])
        self.idx = (-Xmax).argsort()[:self.n_components]
        return self

    def transform(self, X):
        """Transform data"""
        assert self.idx is not None, "PrincipalFFT instance not fitted"
        lib = torch if self.use_torch else np
        return lib.abs(lib.fft.rfft(X)[:, self.idx])

    def fit_transform(self, X):
        """Fit and transform"""
        self.fit(X)
        return self.transform(X)
