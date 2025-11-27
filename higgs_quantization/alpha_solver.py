"""
Alpha solver for computing layer-wise sensitivity coefficients.

This module implements the computation of alpha_l values based on the
Linearity Theorem from the HIGGS paper. The theorem states that:

    PPL_increase ≈ sum_l (alpha_l * noise_norm_l^2)

where alpha_l is the sensitivity coefficient for layer l.
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import logging
import json

logger = logging.getLogger(__name__)


class AlphaSolver:
    """
    Computes alpha_l coefficients using linear regression.

    The linearity theorem states that perplexity increase is approximately
    linear in the layer-wise squared reconstruction error:

        Delta_PPL ≈ sum_l (alpha_l * ||noise_l||^2)

    We compute alpha_l by:
    1. Injecting noise into layers at different bit-widths
    2. Measuring PPL increase for each configuration
    3. Using linear regression to solve for alpha_l values
    """

    def __init__(self):
        """Initialize the alpha solver."""
        self.alpha_values: Dict[str, float] = {}
        self.measurements: List[Dict] = []
        self.regression_model = None

    def add_measurement(
        self,
        layer_name: str,
        bits: int,
        noise_norm_sq: float,
        layer_norm_sq: float,
        ppl_increase: float,
        baseline_ppl: float,
        noisy_ppl: float
    ):
        """
        Add a measurement for alpha computation.

        Args:
            layer_name: Name of the layer
            bits: Bit-width used
            noise_norm_sq: Squared L2 norm of noise
            layer_norm_sq: Squared L2 norm of layer weights
            ppl_increase: Increase in perplexity (Delta PPL)
            baseline_ppl: Baseline perplexity
            noisy_ppl: Perplexity with noise
        """
        self.measurements.append({
            'layer_name': layer_name,
            'bits': bits,
            'noise_norm_sq': noise_norm_sq,
            'layer_norm_sq': layer_norm_sq,
            'ppl_increase': ppl_increase,
            'baseline_ppl': baseline_ppl,
            'noisy_ppl': noisy_ppl,
            'relative_error': np.sqrt(noise_norm_sq / layer_norm_sq) if layer_norm_sq > 0 else 0
        })

    def solve_alpha_single_layer(
        self,
        layer_name: str,
        min_measurements: int = 3
    ) -> float:
        """
        Solve for alpha_l of a single layer using its measurements.

        This assumes we have multiple measurements for the same layer
        at different noise levels (different bit-widths).

        Args:
            layer_name: Name of the layer
            min_measurements: Minimum number of measurements required

        Returns:
            Alpha value for the layer
        """
        # Filter measurements for this layer
        layer_measurements = [
            m for m in self.measurements
            if m['layer_name'] == layer_name
        ]

        if len(layer_measurements) < min_measurements:
            logger.warning(
                f"Insufficient measurements for {layer_name}: "
                f"{len(layer_measurements)} < {min_measurements}"
            )
            return 0.0

        # Extract data for regression
        # X: noise_norm_sq (independent variable)
        # y: ppl_increase (dependent variable)
        X = np.array([m['noise_norm_sq'] for m in layer_measurements]).reshape(-1, 1)
        y = np.array([m['ppl_increase'] for m in layer_measurements])

        # Perform linear regression (forcing intercept through origin)
        # Since the linearity theorem predicts: Delta_PPL = alpha * noise_norm^2

        # Method 1: Fit with intercept (more robust)
        reg = LinearRegression(fit_intercept=True)
        reg.fit(X, y)
        alpha = reg.coef_[0]

        # Method 2: Fit without intercept (theoretically correct)
        # reg_no_intercept = LinearRegression(fit_intercept=False)
        # reg_no_intercept.fit(X, y)
        # alpha_no_intercept = reg_no_intercept.coef_[0]

        # Compute R^2 score
        score = reg.score(X, y)

        logger.info(
            f"Layer {layer_name}: alpha={alpha:.6e}, "
            f"R^2={score:.4f}, intercept={reg.intercept_:.4f}"
        )

        # Ensure alpha is non-negative (physically meaningful)
        alpha = max(0, alpha)

        return alpha

    def solve_alpha_all_layers(
        self,
        layer_names: Optional[List[str]] = None,
        min_measurements: int = 3
    ) -> Dict[str, float]:
        """
        Solve for alpha values of all layers.

        Args:
            layer_names: List of layer names (None = all layers in measurements)
            min_measurements: Minimum measurements per layer

        Returns:
            Dictionary mapping layer names to alpha values
        """
        if layer_names is None:
            # Get unique layer names from measurements
            layer_names = list(set(m['layer_name'] for m in self.measurements))

        self.alpha_values = {}

        for layer_name in layer_names:
            alpha = self.solve_alpha_single_layer(layer_name, min_measurements)
            self.alpha_values[layer_name] = alpha

        logger.info(f"Computed alpha values for {len(self.alpha_values)} layers")

        return self.alpha_values

    def solve_alpha_joint(
        self,
        layer_names: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """
        Solve for alpha values jointly across multiple measurements.

        This is useful when layers are noised together, allowing us to
        solve a system of linear equations.

        The model is:
            PPL_increase = sum_l (alpha_l * noise_norm_l^2)

        Args:
            layer_names: List of layer names

        Returns:
            Dictionary mapping layer names to alpha values
        """
        if layer_names is None:
            layer_names = list(set(m['layer_name'] for m in self.measurements))

        # Create feature matrix
        # Each row is a measurement, each column is a layer
        layer_to_idx = {name: i for i, name in enumerate(layer_names)}
        n_measurements = len(self.measurements)
        n_layers = len(layer_names)

        X = np.zeros((n_measurements, n_layers))
        y = np.zeros(n_measurements)

        for i, measurement in enumerate(self.measurements):
            layer_name = measurement['layer_name']
            if layer_name in layer_to_idx:
                layer_idx = layer_to_idx[layer_name]
                X[i, layer_idx] = measurement['noise_norm_sq']
                y[i] = measurement['ppl_increase']

        # Solve using non-negative least squares (to ensure alpha >= 0)
        from scipy.optimize import nnls

        alphas, residual = nnls(X, y)

        # Store results
        self.alpha_values = {
            layer_names[i]: alphas[i]
            for i in range(n_layers)
        }

        logger.info(f"Joint alpha computation: residual={residual:.4f}")

        return self.alpha_values

    def save_alpha_values(self, filepath: str):
        """
        Save alpha values to JSON file.

        Args:
            filepath: Path to save JSON file
        """
        if not self.alpha_values:
            logger.warning("No alpha values to save")
            return

        # Prepare data for JSON
        data = {
            'alpha_values': self.alpha_values,
            'num_measurements': len(self.measurements),
            'num_layers': len(self.alpha_values)
        }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

        logger.info(f"Saved alpha values to {filepath}")

    def load_alpha_values(self, filepath: str) -> Dict[str, float]:
        """
        Load alpha values from JSON file.

        Args:
            filepath: Path to JSON file

        Returns:
            Dictionary of alpha values
        """
        with open(filepath, 'r') as f:
            data = json.load(f)

        self.alpha_values = data['alpha_values']

        logger.info(
            f"Loaded alpha values for {len(self.alpha_values)} layers "
            f"from {filepath}"
        )

        return self.alpha_values

    def get_layer_alpha(self, layer_name: str) -> float:
        """
        Get alpha value for a specific layer.

        Args:
            layer_name: Layer name

        Returns:
            Alpha value (0 if not found)
        """
        return self.alpha_values.get(layer_name, 0.0)

    def get_top_sensitive_layers(self, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Get the most sensitive layers (highest alpha values).

        Args:
            top_k: Number of top layers to return

        Returns:
            List of (layer_name, alpha) tuples, sorted by alpha
        """
        sorted_layers = sorted(
            self.alpha_values.items(),
            key=lambda x: x[1],
            reverse=True
        )

        return sorted_layers[:top_k]

    def predict_ppl_increase(
        self,
        noise_norms_sq: Dict[str, float]
    ) -> float:
        """
        Predict PPL increase for given noise levels.

        Args:
            noise_norms_sq: Dictionary mapping layer names to squared noise norms

        Returns:
            Predicted PPL increase
        """
        ppl_increase = 0.0

        for layer_name, noise_norm_sq in noise_norms_sq.items():
            alpha = self.get_layer_alpha(layer_name)
            ppl_increase += alpha * noise_norm_sq

        return ppl_increase

    def get_measurement_summary(self) -> Dict:
        """
        Get summary statistics of measurements.

        Returns:
            Dictionary with summary statistics
        """
        if not self.measurements:
            return {}

        ppl_increases = [m['ppl_increase'] for m in self.measurements]
        noise_norms = [m['noise_norm_sq'] for m in self.measurements]

        return {
            'num_measurements': len(self.measurements),
            'num_layers': len(set(m['layer_name'] for m in self.measurements)),
            'ppl_increase_mean': np.mean(ppl_increases),
            'ppl_increase_std': np.std(ppl_increases),
            'ppl_increase_min': np.min(ppl_increases),
            'ppl_increase_max': np.max(ppl_increases),
            'noise_norm_mean': np.mean(noise_norms),
            'noise_norm_std': np.std(noise_norms)
        }
