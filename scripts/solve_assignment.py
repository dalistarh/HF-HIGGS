"""
Script for solving optimal bitwidth assignment using knapsack algorithm.

This script:
1. Loads alpha values from JSON
2. Loads layer metadata
3. Solves for optimal non-uniform bitwidth assignment
4. Saves the assignment to JSON
"""

import argparse
import logging
import sys
import json
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from higgs_quantization import KnapsackSolver

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Solve optimal bitwidth assignment for HIGGS quantization"
    )

    parser.add_argument(
        "--alpha_file",
        type=str,
        required=True,
        help="Path to alpha values JSON file"
    )

    parser.add_argument(
        "--metadata_file",
        type=str,
        required=True,
        help="Path to layer metadata JSON file"
    )

    parser.add_argument(
        "--target_avg_bits",
        type=float,
        default=4.0,
        help="Target average bits per parameter"
    )

    parser.add_argument(
        "--bits_choices",
        type=int,
        nargs="+",
        default=[3, 4, 5, 6, 8],
        help="Available bitwidth choices"
    )

    parser.add_argument(
        "--method",
        type=str,
        default="dp",
        choices=["dp", "greedy"],
        help="Solving method: 'dp' (dynamic programming) or 'greedy'"
    )

    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Output file for assignment (default: auto-generated)"
    )

    parser.add_argument(
        "--allow_uniform",
        action="store_true",
        help="Force uniform bitwidth assignment"
    )

    return parser.parse_args()


def main():
    """Main solving routine."""
    args = parse_args()

    logger.info("="*80)
    logger.info("HIGGS Bitwidth Assignment Solver")
    logger.info("="*80)

    # Load alpha values
    logger.info(f"\nLoading alpha values from: {args.alpha_file}")
    with open(args.alpha_file, 'r') as f:
        alpha_data = json.load(f)
    alpha_values = alpha_data['alpha_values']
    logger.info(f"Loaded {len(alpha_values)} alpha values")

    # Load layer metadata
    logger.info(f"Loading layer metadata from: {args.metadata_file}")
    with open(args.metadata_file, 'r') as f:
        layer_metadata = json.load(f)

    # Extract layer sizes (number of parameters)
    layer_sizes = {
        name: metadata['num_parameters']
        for name, metadata in layer_metadata.items()
        if name in alpha_values
    }
    logger.info(f"Loaded metadata for {len(layer_sizes)} layers")

    # Compute total parameters
    total_params = sum(layer_sizes.values())
    logger.info(f"Total parameters: {total_params:,}")

    # Create solver
    logger.info(f"\nInitializing solver with {len(args.bits_choices)} bitwidth choices")
    solver = KnapsackSolver(
        alpha_values=alpha_values,
        layer_sizes=layer_sizes,
        bits_choices=args.bits_choices
    )

    # Solve
    logger.info(f"\nSolving for target average bits: {args.target_avg_bits}")
    logger.info(f"Method: {args.method}")

    if args.allow_uniform:
        logger.info("Using uniform bitwidth assignment")
        assignment = solver.solve(
            target_avg_bits=args.target_avg_bits,
            allow_mixed=False
        )
    elif args.method == "dp":
        logger.info("Using dynamic programming...")
        assignment = solver.solve(
            target_avg_bits=args.target_avg_bits,
            allow_mixed=True
        )
    else:  # greedy
        logger.info("Using greedy algorithm...")
        assignment = solver.solve_greedy(
            target_avg_bits=args.target_avg_bits
        )

    # Evaluate solution
    logger.info("\nEvaluating solution...")
    metrics = solver.evaluate_assignment(assignment)

    logger.info("\n" + "="*80)
    logger.info("Assignment Results")
    logger.info("="*80)
    logger.info(f"Total cost (expected PPL increase): {metrics['total_cost']:.6e}")
    logger.info(f"Average bits per parameter: {metrics['avg_bits']:.4f}")
    logger.info(f"Total bits: {metrics['total_bits']:,}")
    logger.info(f"Total parameters: {metrics['total_params']:,}")

    logger.info("\nBitwidth distribution:")
    for bits, count in sorted(metrics['bitwidth_distribution'].items()):
        percentage = count / len(assignment) * 100
        logger.info(f"  {bits} bits: {count:4d} layers ({percentage:5.1f}%)")

    # Display some example assignments
    logger.info("\nExample assignments:")
    for i, (name, bits) in enumerate(list(assignment.items())[:10]):
        alpha = alpha_values[name]
        size = layer_sizes[name]
        logger.info(
            f"  {name:50s} -> {bits} bits "
            f"(α={alpha:.2e}, params={size:,})"
        )

    if len(assignment) > 10:
        logger.info(f"  ... and {len(assignment) - 10} more layers")

    # Save assignment
    if args.output_file is None:
        output_file = f"assignment_avg{args.target_avg_bits:.1f}bits.json"
    else:
        output_file = args.output_file

    solver.save_assignment(assignment, output_file)

    logger.info("\n" + "="*80)
    logger.info(f"Assignment saved to: {output_file}")
    logger.info("="*80)


if __name__ == "__main__":
    main()
