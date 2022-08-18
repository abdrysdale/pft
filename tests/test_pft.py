"""Testing script for principal-fft-torch"""
#! /usr/bin/env python3

# Python imports
import os
import sys

# Module imports
import torch
import numpy as np
import pytest

# Local imports
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
from pft import pft

def test_pft():
    
    # Assigns variables 
    amp = 100
    freq = 80
    num_steps = 100
    num_samples = 1000
    t = torch.linspace(0, 2 * torch.pi, num_steps)
    pfa = pft.PrincipalFFT(1)

    signal = torch.zeros((num_samples, num_steps))
    signal += amp * torch.sin(freq * t)

    pfa.fit(signal)

    # Checks if indexes of maximum frequency match
    max_idx = torch.argsort(torch.abs(torch.fft.rfft(signal[0, :])), descending=True)[0]
    assert max_idx == pfa.idx

if __name__ == "__main__":
    test_pft()
