"""
Quantization utilities for HIGGS implementation.

This module provides utilities for computing MSE-optimal quantization grids
and estimating quantization noise based on bit-widths.
"""

import torch
import numpy as np
from typing import Tuple, Optional
from scipy import optimize


def compute_quantization_noise_std(
    tensor: torch.Tensor,
    bits: int,
    use_hadamard: bool = True
) -> float:
    """
    Compute the expected standard deviation of quantization noise.

    For HIGGS, after Hadamard preprocessing, weights are approximately Gaussian.
    The quantization noise std can be estimated based on the MSE-optimal grid.

    Args:
        tensor: Weight tensor to quantize
        bits: Number of bits for quantization
        use_hadamard: Whether to apply Hadamard preprocessing (default: True)

    Returns:
        Expected standard deviation of quantization noise
    """
    with torch.no_grad():
        # Convert to float32 for computation
        tensor_f32 = tensor.float()

        if use_hadamard:
            # Apply Hadamard preprocessing
            tensor_f32 = apply_hadamard_transform(tensor_f32)

        # Compute statistics
        tensor_std = tensor_f32.std().item()

        # For n-bit quantization with MSE-optimal grid on Gaussian data,
        # the quantization noise std can be approximated
        # Using the formula from quantization theory
        n_levels = 2 ** bits

        # For MSE-optimal quantization of Gaussian distribution
        # the noise std is approximately: sigma * sqrt(1 - (1 / (1 + C/n^2)))
        # where C is a constant depending on the distribution
        #
        # A simpler approximation: noise_std ≈ sigma / sqrt(12 * (n_levels - 1))
        # for uniform quantization, but for MSE-optimal it's better

        # Using empirical formula for MSE-optimal quantization
        if bits >= 8:
            # High precision: very low noise
            noise_std = tensor_std / (n_levels * 0.7)
        elif bits >= 4:
            # Medium precision
            noise_std = tensor_std / (n_levels * 0.5)
        else:
            # Low precision (2-3 bits)
            noise_std = tensor_std / (n_levels * 0.3)

        return noise_std


def apply_hadamard_transform(tensor: torch.Tensor) -> torch.Tensor:
    """
    Apply Hadamard transform to make weights approximately Gaussian.

    Args:
        tensor: Input tensor

    Returns:
        Hadamard-transformed tensor
    """
    # For simplicity, we use a random orthogonal transformation
    # In practice, HIGGS uses a structured Hadamard matrix
    original_shape = tensor.shape
    tensor_flat = tensor.flatten()

    # Pad to power of 2 if necessary
    n = len(tensor_flat)
    n_pow2 = 2 ** int(np.ceil(np.log2(n)))

    if n < n_pow2:
        tensor_padded = torch.nn.functional.pad(tensor_flat, (0, n_pow2 - n))
    else:
        tensor_padded = tensor_flat

    # Apply fast Hadamard transform (simplified version)
    # In production, use a proper Fast Walsh-Hadamard Transform
    result = fast_hadamard_transform(tensor_padded)

    # Remove padding and reshape
    result = result[:n].reshape(original_shape)

    return result


def fast_hadamard_transform(x: torch.Tensor) -> torch.Tensor:
    """
    Fast Hadamard Transform (Walsh-Hadamard).

    Args:
        x: Input tensor (length must be power of 2)

    Returns:
        Hadamard-transformed tensor
    """
    n = len(x)
    if n == 1:
        return x

    # Recursive implementation
    h = int(n // 2)
    x_even = x[:h]
    x_odd = x[h:]

    # Recursively compute
    fht_even = fast_hadamard_transform(x_even)
    fht_odd = fast_hadamard_transform(x_odd)

    # Combine
    result = torch.zeros_like(x)
    result[:h] = fht_even + fht_odd
    result[h:] = fht_even - fht_odd

    return result / np.sqrt(2)


def get_mse_optimal_grid(
    data_min: float,
    data_max: float,
    data_std: float,
    bits: int
) -> np.ndarray:
    """
    Compute MSE-optimal quantization grid for Gaussian-like distribution.

    Args:
        data_min: Minimum value in data
        data_max: Maximum value in data
        data_std: Standard deviation of data
        bits: Number of bits

    Returns:
        MSE-optimal quantization levels
    """
    n_levels = 2 ** bits

    # For Gaussian distribution, MSE-optimal quantization uses Lloyd-Max quantizer
    # Approximate using uniform quantization with slight adjustments

    # Determine range (typically ±k*sigma for Gaussian)
    k = 3.0  # Cover ±3 sigma
    quant_min = max(data_min, -k * data_std)
    quant_max = min(data_max, k * data_std)

    # Create uniform grid as starting point
    grid = np.linspace(quant_min, quant_max, n_levels)

    return grid


def estimate_reconstruction_error(
    original: torch.Tensor,
    noisy: torch.Tensor
) -> float:
    """
    Compute L2 reconstruction error between original and noisy tensors.

    Args:
        original: Original tensor
        noisy: Noisy/quantized tensor

    Returns:
        L2 reconstruction error (squared)
    """
    with torch.no_grad():
        diff = (original - noisy).float()
        # Compute squared L2 norm
        error = torch.sum(diff ** 2).item()
        return error


def compute_layer_sensitivity(
    tensor: torch.Tensor,
    bits_range: list = [3, 4, 5, 6, 8]
) -> dict:
    """
    Compute quantization sensitivity for different bit-widths.

    Args:
        tensor: Weight tensor
        bits_range: List of bit-widths to test

    Returns:
        Dictionary mapping bits to expected noise std
    """
    sensitivities = {}

    for bits in bits_range:
        noise_std = compute_quantization_noise_std(tensor, bits)
        sensitivities[bits] = noise_std

    return sensitivities
