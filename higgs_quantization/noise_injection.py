"""
Noise injection module for simulating quantization effects.

This module implements noise injection to simulate the effects of quantization
without actually quantizing the weights. This is used to measure the sensitivity
of each layer to quantization.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Union
from contextlib import contextmanager
from .quantization_utils import compute_quantization_noise_std, estimate_reconstruction_error


class NoiseInjector:
    """
    Injects Gaussian noise into model layers to simulate quantization.

    The noise level is calibrated to match the expected quantization error
    for a given bit-width.
    """

    def __init__(self, model: nn.Module, device: Optional[torch.device] = None):
        """
        Initialize the noise injector.

        Args:
            model: PyTorch model
            device: Device to use for computations
        """
        self.model = model
        self.device = device or next(model.parameters()).device
        self.original_weights: Dict[str, torch.Tensor] = {}
        self.current_noise: Dict[str, torch.Tensor] = {}

    def inject_noise(
        self,
        layer_name: str,
        module: nn.Module,
        bits: int,
        use_hadamard: bool = True
    ) -> Tuple[float, float]:
        """
        Inject noise into a specific layer to simulate quantization.

        Args:
            layer_name: Name of the layer
            module: The module to inject noise into
            bits: Target bit-width for quantization simulation
            use_hadamard: Whether to use Hadamard preprocessing

        Returns:
            Tuple of (noise_norm, layer_norm)
        """
        if not hasattr(module, 'weight'):
            raise ValueError(f"Module {layer_name} does not have weights")

        # Store original weights if not already stored
        if layer_name not in self.original_weights:
            self.original_weights[layer_name] = module.weight.data.clone()

        # Compute noise std based on quantization bit-width
        noise_std = compute_quantization_noise_std(
            module.weight.data,
            bits=bits,
            use_hadamard=use_hadamard
        )

        # Generate Gaussian noise with the computed std
        noise = torch.randn_like(module.weight.data) * noise_std

        # Store noise
        self.current_noise[layer_name] = noise

        # Add noise to weights
        module.weight.data = self.original_weights[layer_name] + noise

        # Compute norms for alpha computation
        noise_norm = torch.norm(noise).item() ** 2  # Squared L2 norm
        layer_norm = torch.norm(self.original_weights[layer_name]).item() ** 2

        return noise_norm, layer_norm

    def inject_noise_multiple_layers(
        self,
        layer_specs: List[Tuple[str, nn.Module, int]],
        use_hadamard: bool = True
    ) -> Dict[str, Tuple[float, float]]:
        """
        Inject noise into multiple layers simultaneously.

        Args:
            layer_specs: List of (layer_name, module, bits) tuples
            use_hadamard: Whether to use Hadamard preprocessing

        Returns:
            Dictionary mapping layer names to (noise_norm, layer_norm) tuples
        """
        results = {}

        for layer_name, module, bits in layer_specs:
            noise_norm, layer_norm = self.inject_noise(
                layer_name, module, bits, use_hadamard
            )
            results[layer_name] = (noise_norm, layer_norm)

        return results

    def remove_noise(self, layer_name: Optional[str] = None):
        """
        Remove noise from layer(s) and restore original weights.

        Args:
            layer_name: Specific layer to restore, or None to restore all
        """
        if layer_name is not None:
            # Restore specific layer
            if layer_name in self.original_weights:
                # Find the module
                module = self._get_module_by_name(layer_name)
                if module is not None and hasattr(module, 'weight'):
                    module.weight.data = self.original_weights[layer_name].clone()
                    del self.current_noise[layer_name]
        else:
            # Restore all layers
            for name, original_weight in self.original_weights.items():
                module = self._get_module_by_name(name)
                if module is not None and hasattr(module, 'weight'):
                    module.weight.data = original_weight.clone()
            self.current_noise.clear()

    def _get_module_by_name(self, name: str) -> Optional[nn.Module]:
        """Get module by its name in the model."""
        parts = name.split('.')
        module = self.model
        for part in parts:
            if hasattr(module, part):
                module = getattr(module, part)
            else:
                return None
        return module

    def get_noise_stats(self, layer_name: str) -> Dict[str, float]:
        """
        Get statistics about the injected noise for a layer.

        Args:
            layer_name: Name of the layer

        Returns:
            Dictionary with noise statistics
        """
        if layer_name not in self.current_noise:
            return {}

        noise = self.current_noise[layer_name]
        original = self.original_weights[layer_name]

        return {
            'noise_std': noise.std().item(),
            'noise_mean': noise.mean().item(),
            'noise_norm': torch.norm(noise).item(),
            'snr': (torch.norm(original) / torch.norm(noise)).item(),
            'relative_error': (torch.norm(noise) / torch.norm(original)).item()
        }

    @contextmanager
    def temporary_noise(
        self,
        layer_specs: List[Tuple[str, nn.Module, int]],
        use_hadamard: bool = True
    ):
        """
        Context manager for temporary noise injection.

        Usage:
            with injector.temporary_noise([(name, module, bits)]):
                # Noise is injected
                output = model(input)
            # Noise is automatically removed

        Args:
            layer_specs: List of (layer_name, module, bits) tuples
            use_hadamard: Whether to use Hadamard preprocessing
        """
        # Inject noise
        results = self.inject_noise_multiple_layers(layer_specs, use_hadamard)

        try:
            yield results
        finally:
            # Remove all noise
            self.remove_noise()

    def clear(self):
        """Clear all stored weights and noise."""
        self.remove_noise()
        self.original_weights.clear()
        self.current_noise.clear()


class QuantizationSimulator:
    """
    High-level interface for simulating quantization across different bit-widths.
    """

    def __init__(
        self,
        model: nn.Module,
        bits_range: List[int] = [3, 4, 5, 6, 8],
        device: Optional[torch.device] = None
    ):
        """
        Initialize the quantization simulator.

        Args:
            model: PyTorch model
            bits_range: List of bit-widths to simulate
            device: Device to use
        """
        self.model = model
        self.bits_range = bits_range
        self.device = device or next(model.parameters()).device
        self.injector = NoiseInjector(model, device)

    def simulate_layer_quantization(
        self,
        layer_name: str,
        module: nn.Module,
        bits: int
    ) -> Dict[str, float]:
        """
        Simulate quantization of a single layer.

        Args:
            layer_name: Name of the layer
            module: Module to simulate
            bits: Bit-width

        Returns:
            Dictionary with simulation results
        """
        noise_norm, layer_norm = self.injector.inject_noise(
            layer_name, module, bits
        )

        stats = self.injector.get_noise_stats(layer_name)
        stats['noise_norm_sq'] = noise_norm
        stats['layer_norm_sq'] = layer_norm
        stats['bits'] = bits

        return stats

    def simulate_all_bitwidths(
        self,
        layer_name: str,
        module: nn.Module
    ) -> Dict[int, Dict[str, float]]:
        """
        Simulate quantization at all bit-widths for a layer.

        Args:
            layer_name: Name of the layer
            module: Module to simulate

        Returns:
            Dictionary mapping bit-widths to simulation results
        """
        results = {}

        for bits in self.bits_range:
            # Inject noise
            stats = self.simulate_layer_quantization(layer_name, module, bits)
            results[bits] = stats

            # Remove noise before next simulation
            self.injector.remove_noise(layer_name)

        return results

    def reset(self):
        """Reset the simulator state."""
        self.injector.clear()
