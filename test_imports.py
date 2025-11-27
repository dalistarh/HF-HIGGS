"""
Quick test to verify all imports work correctly.
"""

import sys
print("Testing HIGGS quantization package imports...")

try:
    from higgs_quantization import (
        NoiseInjector,
        QuantizationSimulator,
        CalibrationDataset,
        PerplexityEvaluator,
        AlphaSolver,
        KnapsackSolver,
        ModelHandler,
        extract_linear_layers,
        compute_quantization_noise_std,
        get_mse_optimal_grid,
    )
    print("✓ All imports successful!")

    # Test basic functionality
    print("\nTesting basic functionality...")

    # Test AlphaSolver
    solver = AlphaSolver()
    solver.add_measurement(
        layer_name="test_layer",
        bits=4,
        noise_norm_sq=1.0,
        layer_norm_sq=100.0,
        ppl_increase=0.1,
        baseline_ppl=10.0,
        noisy_ppl=10.1
    )
    print("✓ AlphaSolver works")

    # Test KnapsackSolver
    knapsack = KnapsackSolver(
        alpha_values={"layer1": 0.001, "layer2": 0.002},
        layer_sizes={"layer1": 1000, "layer2": 2000},
        bits_choices=[4, 8]
    )
    assignment = knapsack.solve(target_avg_bits=6.0, allow_mixed=True)
    print("✓ KnapsackSolver works")

    print("\n" + "="*50)
    print("All tests passed!")
    print("="*50)

except ImportError as e:
    print(f"✗ Import error: {e}")
    sys.exit(1)
except Exception as e:
    print(f"✗ Error during testing: {e}")
    sys.exit(1)
