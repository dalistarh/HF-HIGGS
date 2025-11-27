"""
Knapsack solver for optimal non-uniform bitwidth assignment.

This module implements dynamic programming to solve the optimal bitwidth
assignment problem, minimizing expected PPL increase subject to a
compression constraint.

Problem formulation:
    minimize: sum_l (alpha_l * noise_norm_l^2(bits_l))
    subject to: sum_l (num_params_l * bits_l) <= total_budget

where noise_norm_l^2(bits) is the expected squared quantization noise
for layer l at bitwidth bits.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
import json

logger = logging.getLogger(__name__)


class KnapsackSolver:
    """
    Solves the optimal bitwidth assignment problem using dynamic programming.
    """

    def __init__(
        self,
        alpha_values: Dict[str, float],
        layer_sizes: Dict[str, int],
        bits_choices: List[int] = [3, 4, 5, 6, 8]
    ):
        """
        Initialize the knapsack solver.

        Args:
            alpha_values: Dictionary mapping layer names to alpha values
            layer_sizes: Dictionary mapping layer names to number of parameters
            bits_choices: List of available bitwidth choices
        """
        self.alpha_values = alpha_values
        self.layer_sizes = layer_sizes
        self.bits_choices = sorted(bits_choices)

        # Compute noise norms for each layer at each bitwidth
        self.noise_costs: Dict[str, Dict[int, float]] = {}
        self.compute_noise_costs()

    def compute_noise_costs(self):
        """
        Compute expected noise cost (alpha * noise_norm^2) for each layer
        at each bitwidth.

        This uses a simplified model where noise_norm^2 decreases
        exponentially with bits.
        """
        for layer_name, alpha in self.alpha_values.items():
            self.noise_costs[layer_name] = {}

            # Model: noise_norm^2(b) = C * 2^(-2*b) for some constant C
            # We normalize based on the layer size
            layer_size = self.layer_sizes.get(layer_name, 1)

            for bits in self.bits_choices:
                # Simplified noise model: noise decreases exponentially with bits
                # Higher bits = lower noise
                # noise_norm^2 ∝ layer_size / (2^(2*bits))

                base_noise = layer_size * (4 ** -bits)  # 4^(-bits) = 2^(-2*bits)

                # Cost = alpha * noise_norm^2
                cost = alpha * base_noise

                self.noise_costs[layer_name][bits] = cost

    def set_noise_costs_from_measurements(
        self,
        measured_costs: Dict[str, Dict[int, float]]
    ):
        """
        Set noise costs from actual measurements instead of using the model.

        Args:
            measured_costs: Dictionary mapping layer names to
                          {bits: measured_noise_norm_sq} dictionaries
        """
        for layer_name in self.alpha_values.keys():
            if layer_name in measured_costs:
                self.noise_costs[layer_name] = {}

                for bits, noise_norm_sq in measured_costs[layer_name].items():
                    alpha = self.alpha_values[layer_name]
                    cost = alpha * noise_norm_sq
                    self.noise_costs[layer_name][bits] = cost

    def solve(
        self,
        target_avg_bits: float,
        allow_mixed: bool = True
    ) -> Dict[str, int]:
        """
        Solve for optimal bitwidth assignment.

        Args:
            target_avg_bits: Target average bits per parameter
            allow_mixed: Whether to allow mixed bitwidths (True) or
                        uniform bitwidth (False)

        Returns:
            Dictionary mapping layer names to assigned bitwidths
        """
        if not allow_mixed:
            # For uniform quantization, just pick the closest available bitwidth
            closest_bits = min(self.bits_choices, key=lambda b: abs(b - target_avg_bits))
            return {name: closest_bits for name in self.alpha_values.keys()}

        # Compute total budget
        total_params = sum(self.layer_sizes.values())
        total_budget = int(total_params * target_avg_bits)

        logger.info(
            f"Solving knapsack: {len(self.alpha_values)} layers, "
            f"total_params={total_params:,}, budget={total_budget:,} bits "
            f"(avg={target_avg_bits:.2f} bits/param)"
        )

        # Use dynamic programming
        assignment = self._solve_dp(total_budget)

        # Verify the solution
        actual_bits = sum(
            self.layer_sizes[name] * bits
            for name, bits in assignment.items()
        )
        actual_avg_bits = actual_bits / total_params

        logger.info(
            f"Solution: avg_bits={actual_avg_bits:.3f}, "
            f"target={target_avg_bits:.3f}"
        )

        return assignment

    def _solve_dp(self, total_budget: int) -> Dict[str, int]:
        """
        Solve using dynamic programming.

        Args:
            total_budget: Total bit budget

        Returns:
            Optimal bitwidth assignment
        """
        layer_names = list(self.alpha_values.keys())
        n_layers = len(layer_names)

        # DP table: dp[i][b] = minimum cost using first i layers with budget b
        # For efficiency, we use a rolling array

        # Initialize
        max_budget = total_budget + 1
        prev_dp = [float('inf')] * max_budget
        prev_choice = [[None] * max_budget for _ in range(n_layers)]

        # Base case: 0 layers, 0 budget
        prev_dp[0] = 0

        # Fill DP table
        for i in range(n_layers):
            layer_name = layer_names[i]
            layer_size = self.layer_sizes[layer_name]

            curr_dp = [float('inf')] * max_budget

            for budget in range(max_budget):
                if prev_dp[budget] == float('inf'):
                    continue

                # Try each bitwidth choice for this layer
                for bits in self.bits_choices:
                    bits_used = layer_size * bits
                    new_budget = budget + bits_used

                    if new_budget < max_budget:
                        cost = self.noise_costs[layer_name][bits]
                        new_cost = prev_dp[budget] + cost

                        if new_cost < curr_dp[new_budget]:
                            curr_dp[new_budget] = new_cost
                            prev_choice[i][new_budget] = (budget, bits)

            prev_dp = curr_dp

        # Find the best solution within budget
        best_budget = total_budget
        best_cost = prev_dp[total_budget]

        # If exact budget is not achievable, find closest
        if best_cost == float('inf'):
            for b in range(total_budget, -1, -1):
                if prev_dp[b] != float('inf'):
                    best_budget = b
                    best_cost = prev_dp[b]
                    break

        if best_cost == float('inf'):
            logger.error("Failed to find feasible solution")
            # Fall back to minimum bitwidth for all layers
            min_bits = min(self.bits_choices)
            return {name: min_bits for name in layer_names}

        # Backtrack to get the assignment
        assignment = {}
        current_budget = best_budget

        for i in range(n_layers - 1, -1, -1):
            if prev_choice[i][current_budget] is None:
                # Should not happen if solution is feasible
                assignment[layer_names[i]] = min(self.bits_choices)
                continue

            prev_budget, bits = prev_choice[i][current_budget]
            assignment[layer_names[i]] = bits
            current_budget = prev_budget

        return assignment

    def solve_greedy(
        self,
        target_avg_bits: float
    ) -> Dict[str, int]:
        """
        Solve using a greedy approach (faster but potentially suboptimal).

        The greedy strategy assigns lower bits to layers with lower alpha values
        (less sensitive layers).

        Args:
            target_avg_bits: Target average bits

        Returns:
            Bitwidth assignment
        """
        total_params = sum(self.layer_sizes.values())
        total_budget = int(total_params * target_avg_bits)

        # Sort layers by alpha (sensitivity)
        sorted_layers = sorted(
            self.alpha_values.items(),
            key=lambda x: x[1]
        )

        # Start with minimum bitwidth for all
        min_bits = min(self.bits_choices)
        max_bits = max(self.bits_choices)

        assignment = {name: min_bits for name in self.alpha_values.keys()}

        # Compute current budget usage
        current_budget = sum(
            self.layer_sizes[name] * min_bits
            for name in assignment.keys()
        )

        # Greedily increase bitwidth for most sensitive layers
        for layer_name, alpha in reversed(sorted_layers):
            layer_size = self.layer_sizes[layer_name]

            # Try to increase bitwidth
            for bits in self.bits_choices:
                if bits <= assignment[layer_name]:
                    continue

                bits_needed = layer_size * (bits - assignment[layer_name])

                if current_budget + bits_needed <= total_budget:
                    current_budget += bits_needed
                    assignment[layer_name] = bits

                    if bits >= max_bits:
                        break

        return assignment

    def evaluate_assignment(
        self,
        assignment: Dict[str, int]
    ) -> Dict[str, float]:
        """
        Evaluate a bitwidth assignment.

        Args:
            assignment: Dictionary mapping layer names to bitwidths

        Returns:
            Dictionary with evaluation metrics
        """
        total_cost = 0.0
        total_bits = 0
        total_params = 0

        for layer_name, bits in assignment.items():
            layer_size = self.layer_sizes[layer_name]
            cost = self.noise_costs[layer_name][bits]

            total_cost += cost
            total_bits += layer_size * bits
            total_params += layer_size

        avg_bits = total_bits / total_params if total_params > 0 else 0

        # Count bitwidth distribution
        bitwidth_distribution = {}
        for bits in assignment.values():
            bitwidth_distribution[bits] = bitwidth_distribution.get(bits, 0) + 1

        return {
            'total_cost': total_cost,
            'avg_bits': avg_bits,
            'total_bits': total_bits,
            'total_params': total_params,
            'bitwidth_distribution': bitwidth_distribution
        }

    def save_assignment(
        self,
        assignment: Dict[str, int],
        filepath: str
    ):
        """
        Save bitwidth assignment to JSON file.

        Args:
            assignment: Bitwidth assignment
            filepath: Path to save file
        """
        metrics = self.evaluate_assignment(assignment)

        data = {
            'assignment': assignment,
            'metrics': metrics
        }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

        logger.info(f"Saved assignment to {filepath}")

    def load_assignment(self, filepath: str) -> Dict[str, int]:
        """
        Load bitwidth assignment from JSON file.

        Args:
            filepath: Path to JSON file

        Returns:
            Bitwidth assignment
        """
        with open(filepath, 'r') as f:
            data = json.load(f)

        assignment = data['assignment']

        logger.info(
            f"Loaded assignment from {filepath}: "
            f"avg_bits={data['metrics']['avg_bits']:.2f}"
        )

        return assignment
