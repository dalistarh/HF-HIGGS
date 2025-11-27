"""
HIGGS Non-Uniform Quantization Package

Implementation of the HIGGS (Hadamard Incoherence with Gaussian MSE-optimal GridS)
quantization approach based on the Linearity Theorem.

Reference: "Pushing the Limits of Large Language Model Quantization via the Linearity Theorem"
           https://arxiv.org/abs/2411.17525
"""

from .noise_injection import NoiseInjector, QuantizationSimulator
from .calibration import CalibrationDataset, PerplexityEvaluator
from .alpha_solver import AlphaSolver
from .knapsack import KnapsackSolver
from .model_utils import ModelHandler, extract_linear_layers
from .quantization_utils import compute_quantization_noise_std, get_mse_optimal_grid

__version__ = "0.1.0"

__all__ = [
    "NoiseInjector",
    "QuantizationSimulator",
    "CalibrationDataset",
    "PerplexityEvaluator",
    "AlphaSolver",
    "KnapsackSolver",
    "ModelHandler",
    "extract_linear_layers",
    "compute_quantization_noise_std",
    "get_mse_optimal_grid",
]
