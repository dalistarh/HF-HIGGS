"""
Basic usage example for HIGGS quantization.

This example demonstrates the complete workflow:
1. Load a small model
2. Calibrate alpha values
3. Solve for optimal bitwidth assignment
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from higgs_quantization import (
    ModelHandler,
    CalibrationDataset,
    PerplexityEvaluator,
    NoiseInjector,
    AlphaSolver,
    KnapsackSolver
)


def main():
    """Run basic example."""
    print("="*80)
    print("HIGGS Quantization - Basic Example")
    print("="*80)

    # Use a small model for testing
    model_name = "gpt2"  # Small model for quick testing
    print(f"\nModel: {model_name}")

    # Step 1: Load model
    print("\n[1/6] Loading model...")
    handler = ModelHandler(
        model_name=model_name,
        torch_dtype=torch.float32  # Use FP32 for CPU
    )
    model = handler.load_model(device_map="cpu")
    model.eval()

    # Step 2: Extract linear layers
    print("[2/6] Extracting linear layers...")
    linear_layers = handler.extract_linear_layers(
        exclude_patterns=['lm_head', 'wte', 'wpe']  # Exclude embeddings
    )
    print(f"Found {len(linear_layers)} linear layers")

    # Limit to first 5 layers for quick demo
    layer_names = list(linear_layers.keys())[:5]
    print(f"Using {len(layer_names)} layers for demo")

    # Step 3: Load calibration data
    print("[3/6] Loading calibration data...")
    calib = CalibrationDataset(
        tokenizer_name=model_name,
        dataset_name="wikitext",
        num_samples=10,  # Small number for demo
        max_length=512
    )
    calib.load_tokenizer()
    samples = calib.load_dataset()
    print(f"Loaded {len(samples)} calibration samples")

    # Step 4: Measure baseline PPL
    print("[4/6] Measuring baseline perplexity...")
    evaluator = PerplexityEvaluator(model, calib.tokenizer)
    baseline_ppl = evaluator.evaluate_batched(samples, batch_size=1, verbose=False)
    print(f"Baseline PPL: {baseline_ppl:.4f}")

    # Step 5: Calibrate alpha values
    print("[5/6] Calibrating alpha values...")
    injector = NoiseInjector(model)
    solver = AlphaSolver()

    bits_range = [4, 6, 8]  # Test fewer bitwidths for demo

    for i, layer_name in enumerate(layer_names):
        module = linear_layers[layer_name]
        print(f"\n  Layer {i+1}/{len(layer_names)}: {layer_name}")

        for bits in bits_range:
            # Inject noise
            noise_norm_sq, layer_norm_sq = injector.inject_noise(
                layer_name, module, bits
            )

            # Measure PPL
            noisy_ppl = evaluator.evaluate_batched(
                samples, batch_size=1, verbose=False
            )
            ppl_increase = noisy_ppl - baseline_ppl

            print(f"    {bits}-bit: PPL={noisy_ppl:.4f} (Δ={ppl_increase:.4f})")

            # Record measurement
            solver.add_measurement(
                layer_name=layer_name,
                bits=bits,
                noise_norm_sq=noise_norm_sq,
                layer_norm_sq=layer_norm_sq,
                ppl_increase=ppl_increase,
                baseline_ppl=baseline_ppl,
                noisy_ppl=noisy_ppl
            )

            # Remove noise
            injector.remove_noise(layer_name)

    # Solve for alpha values
    print("\nSolving for alpha values...")
    alpha_values = solver.solve_alpha_all_layers(layer_names)

    print("\nAlpha values:")
    for name, alpha in alpha_values.items():
        print(f"  {name:50s}: {alpha:.6e}")

    # Step 6: Solve for optimal bitwidth assignment
    print("\n[6/6] Solving for optimal bitwidth assignment...")

    # Get layer sizes
    layer_sizes = {
        name: handler.layer_metadata[name]['num_parameters']
        for name in layer_names
    }

    # Create knapsack solver
    knapsack = KnapsackSolver(
        alpha_values=alpha_values,
        layer_sizes=layer_sizes,
        bits_choices=bits_range
    )

    # Solve for 5-bit average
    target_bits = 5.0
    print(f"\nTarget average: {target_bits} bits/parameter")

    assignment = knapsack.solve(target_avg_bits=target_bits, allow_mixed=True)

    # Evaluate
    metrics = knapsack.evaluate_assignment(assignment)

    print("\nOptimal assignment:")
    for name, bits in assignment.items():
        alpha = alpha_values[name]
        size = layer_sizes[name]
        print(
            f"  {name:50s} -> {bits} bits "
            f"(α={alpha:.2e}, params={size:,})"
        )

    print("\nMetrics:")
    print(f"  Average bits: {metrics['avg_bits']:.3f}")
    print(f"  Expected cost: {metrics['total_cost']:.6e}")
    print(f"  Bitwidth distribution: {metrics['bitwidth_distribution']}")

    print("\n" + "="*80)
    print("Example complete!")
    print("="*80)


if __name__ == "__main__":
    main()
