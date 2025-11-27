"""
Main script for HIGGS alpha calibration.

This script:
1. Loads a model from HuggingFace
2. Loads calibration data
3. For each layer, injects noise at different bitwidths
4. Measures PPL impact
5. Solves for alpha_l values
6. Saves alpha values to JSON
"""

import argparse
import logging
import sys
import torch
import json
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from higgs_quantization import (
    ModelHandler,
    CalibrationDataset,
    PerplexityEvaluator,
    NoiseInjector,
    AlphaSolver
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Calibrate alpha values for HIGGS quantization"
    )

    # Model arguments
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="HuggingFace model name or path"
    )

    parser.add_argument(
        "--device_map",
        type=str,
        default="auto",
        help="Device map for model loading"
    )

    parser.add_argument(
        "--torch_dtype",
        type=str,
        default="float16",
        choices=["float16", "float32", "bfloat16"],
        help="Model data type"
    )

    # Calibration arguments
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="HuggingFaceFW/fineweb",
        help="Calibration dataset name"
    )

    parser.add_argument(
        "--num_samples",
        type=int,
        default=100,
        help="Number of calibration samples"
    )

    parser.add_argument(
        "--max_length",
        type=int,
        default=2048,
        help="Maximum sequence length"
    )

    # Quantization arguments
    parser.add_argument(
        "--bits_range",
        type=int,
        nargs="+",
        default=[3, 4, 5, 6, 8],
        help="Bitwidths to test"
    )

    parser.add_argument(
        "--layers_per_step",
        type=int,
        default=1,
        help="Number of layers to noise simultaneously"
    )

    parser.add_argument(
        "--include_patterns",
        type=str,
        nargs="*",
        default=None,
        help="Layer name patterns to include"
    )

    parser.add_argument(
        "--exclude_patterns",
        type=str,
        nargs="*",
        default=None,
        help="Layer name patterns to exclude"
    )

    # Output arguments
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./higgs_outputs",
        help="Output directory for results"
    )

    parser.add_argument(
        "--save_measurements",
        action="store_true",
        help="Save detailed measurements to JSON"
    )

    # Processing arguments
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for PPL evaluation"
    )

    return parser.parse_args()


def main():
    """Main calibration routine."""
    args = parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Convert torch dtype
    dtype_map = {
        "float16": torch.float16,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16
    }
    torch_dtype = dtype_map[args.torch_dtype]

    logger.info("="*80)
    logger.info("HIGGS Alpha Calibration")
    logger.info("="*80)
    logger.info(f"Model: {args.model_name}")
    logger.info(f"Dataset: {args.dataset_name}")
    logger.info(f"Calibration samples: {args.num_samples}")
    logger.info(f"Bitwidths: {args.bits_range}")
    logger.info("="*80)

    # Step 1: Load model
    logger.info("\n[Step 1/6] Loading model...")
    model_handler = ModelHandler(
        model_name=args.model_name,
        torch_dtype=torch_dtype
    )
    model = model_handler.load_model(device_map=args.device_map)
    model.eval()

    # Step 2: Extract linear layers
    logger.info("\n[Step 2/6] Extracting linear layers...")
    linear_layers = model_handler.extract_linear_layers(
        include_patterns=args.include_patterns,
        exclude_patterns=args.exclude_patterns
    )
    logger.info(f"Found {len(linear_layers)} linear layers")

    # Step 3: Load calibration data
    logger.info("\n[Step 3/6] Loading calibration data...")
    calib_dataset = CalibrationDataset(
        tokenizer_name=args.model_name,
        dataset_name=args.dataset_name,
        num_samples=args.num_samples,
        max_length=args.max_length
    )
    calib_dataset.load_tokenizer()
    samples = calib_dataset.load_dataset()

    # Step 4: Measure baseline PPL
    logger.info("\n[Step 4/6] Measuring baseline perplexity...")
    evaluator = PerplexityEvaluator(
        model=model,
        tokenizer=calib_dataset.tokenizer
    )
    baseline_ppl = evaluator.evaluate_batched(
        samples,
        batch_size=args.batch_size,
        verbose=True
    )
    logger.info(f"Baseline PPL: {baseline_ppl:.4f}")

    # Step 5: Calibrate alpha values
    logger.info("\n[Step 5/6] Calibrating alpha values...")
    logger.info("This may take a while...")

    noise_injector = NoiseInjector(model)
    alpha_solver = AlphaSolver()

    layer_names = list(linear_layers.keys())
    total_experiments = len(layer_names) * len(args.bits_range)
    experiment_count = 0

    for layer_name in layer_names:
        module = linear_layers[layer_name]

        logger.info(f"\nProcessing layer: {layer_name}")

        for bits in args.bits_range:
            experiment_count += 1
            logger.info(
                f"  [{experiment_count}/{total_experiments}] "
                f"Testing {bits}-bit quantization..."
            )

            # Inject noise
            noise_norm_sq, layer_norm_sq = noise_injector.inject_noise(
                layer_name, module, bits
            )

            # Measure PPL with noise
            noisy_ppl = evaluator.evaluate_batched(
                samples,
                batch_size=args.batch_size,
                verbose=False
            )

            ppl_increase = noisy_ppl - baseline_ppl

            logger.info(
                f"    PPL: {noisy_ppl:.4f} (Δ={ppl_increase:.4f}), "
                f"noise_norm²={noise_norm_sq:.2e}, "
                f"layer_norm²={layer_norm_sq:.2e}"
            )

            # Record measurement
            alpha_solver.add_measurement(
                layer_name=layer_name,
                bits=bits,
                noise_norm_sq=noise_norm_sq,
                layer_norm_sq=layer_norm_sq,
                ppl_increase=ppl_increase,
                baseline_ppl=baseline_ppl,
                noisy_ppl=noisy_ppl
            )

            # Remove noise
            noise_injector.remove_noise(layer_name)

    # Step 6: Solve for alpha values
    logger.info("\n[Step 6/6] Solving for alpha values...")
    alpha_values = alpha_solver.solve_alpha_all_layers(
        layer_names=layer_names,
        min_measurements=len(args.bits_range)
    )

    # Display results
    logger.info("\n" + "="*80)
    logger.info("Alpha Values Summary")
    logger.info("="*80)

    top_sensitive = alpha_solver.get_top_sensitive_layers(top_k=10)
    logger.info("\nTop 10 most sensitive layers:")
    for i, (name, alpha) in enumerate(top_sensitive, 1):
        logger.info(f"{i:2d}. {name:50s} α={alpha:.6e}")

    measurement_summary = alpha_solver.get_measurement_summary()
    logger.info("\nMeasurement statistics:")
    for key, value in measurement_summary.items():
        logger.info(f"  {key}: {value}")

    # Save results
    alpha_output = output_dir / "alpha_values.json"
    alpha_solver.save_alpha_values(str(alpha_output))

    if args.save_measurements:
        measurements_output = output_dir / "measurements.json"
        with open(measurements_output, 'w') as f:
            json.dump(alpha_solver.measurements, f, indent=2)
        logger.info(f"Saved measurements to {measurements_output}")

    # Save layer metadata
    metadata_output = output_dir / "layer_metadata.json"
    with open(metadata_output, 'w') as f:
        json.dump(model_handler.layer_metadata, f, indent=2)
    logger.info(f"Saved layer metadata to {metadata_output}")

    logger.info("\n" + "="*80)
    logger.info("Calibration complete!")
    logger.info(f"Results saved to: {output_dir}")
    logger.info("="*80)


if __name__ == "__main__":
    main()
