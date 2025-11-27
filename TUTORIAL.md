# HIGGS Quantization Tutorial

A step-by-step guide to using the HIGGS quantization package.

## Table of Contents

1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [Detailed Walkthrough](#detailed-walkthrough)
4. [Advanced Usage](#advanced-usage)
5. [Troubleshooting](#troubleshooting)

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended, but CPU works too)
- 16GB+ RAM (32GB+ for large models)

### Install Package

```bash
# Clone repository
git clone https://github.com/yourusername/higgs-quantization.git
cd higgs-quantization

# Install dependencies
pip install -e .

# Or install from requirements.txt
pip install -r requirements.txt
```

### Verify Installation

```bash
python test_imports.py
```

If you see "All tests passed!", you're ready to go!

## Quick Start

### 5-Minute Example

```bash
# 1. Calibrate alpha values (on a small model for testing)
python scripts/calibrate_alphas.py \
    --model_name gpt2 \
    --num_samples 10 \
    --output_dir ./outputs/gpt2

# 2. Solve for optimal bitwidth assignment
python scripts/solve_assignment.py \
    --alpha_file ./outputs/gpt2/alpha_values.json \
    --metadata_file ./outputs/gpt2/layer_metadata.json \
    --target_avg_bits 4.0
```

That's it! You now have optimal bitwidth assignments saved to JSON.

## Detailed Walkthrough

### Step 1: Understanding Your Model

First, let's inspect what layers we're working with:

```python
from higgs_quantization import ModelHandler

# Load model
handler = ModelHandler("gpt2")
model = handler.load_model()

# Extract linear layers
linear_layers = handler.extract_linear_layers()

print(f"Total layers: {len(linear_layers)}")
print(f"Total parameters: {handler.count_parameters():,}")

# Group by transformer block
blocks = handler.group_layers_by_transformer_block()
print(f"Transformer blocks: {len(blocks)}")
```

### Step 2: Prepare Calibration Data

```python
from higgs_quantization import CalibrationDataset

# Load calibration data
calib = CalibrationDataset(
    tokenizer_name="gpt2",
    dataset_name="wikitext",  # or "HuggingFaceFW/fineweb"
    num_samples=100,
    max_length=2048
)

# Load tokenizer and dataset
calib.load_tokenizer()
samples = calib.load_dataset()

print(f"Loaded {len(samples)} calibration samples")
print(f"Sample length: {samples[0]['input_ids'].shape}")
```

### Step 3: Measure Baseline Perplexity

Before injecting any noise, measure the baseline:

```python
from higgs_quantization import PerplexityEvaluator

evaluator = PerplexityEvaluator(model, calib.tokenizer)

# Measure baseline PPL
baseline_ppl = evaluator.evaluate_batched(
    samples,
    batch_size=1,
    verbose=True
)

print(f"Baseline perplexity: {baseline_ppl:.4f}")
```

**Expected output**: For GPT-2 on Wikitext, baseline PPL should be ~30-40.

### Step 4: Inject Noise and Measure Impact

Now we simulate quantization by injecting noise:

```python
from higgs_quantization import NoiseInjector

injector = NoiseInjector(model)

# Test one layer at 4-bit quantization
layer_name = list(linear_layers.keys())[0]
module = linear_layers[layer_name]

# Inject noise simulating 4-bit quantization
noise_norm_sq, layer_norm_sq = injector.inject_noise(
    layer_name, module, bits=4
)

# Measure PPL with noise
noisy_ppl = evaluator.evaluate_batched(samples, verbose=False)
ppl_increase = noisy_ppl - baseline_ppl

print(f"Layer: {layer_name}")
print(f"Noisy PPL: {noisy_ppl:.4f}")
print(f"PPL increase: {ppl_increase:.4f}")
print(f"Noise norm²: {noise_norm_sq:.2e}")
print(f"Layer norm²: {layer_norm_sq:.2e}")

# IMPORTANT: Remove noise before next test
injector.remove_noise(layer_name)
```

### Step 5: Calibrate All Layers

Now repeat for all layers and all bitwidths:

```python
from higgs_quantization import AlphaSolver

solver = AlphaSolver()
bits_range = [3, 4, 5, 6, 8]

for layer_name, module in linear_layers.items():
    print(f"\nProcessing: {layer_name}")

    for bits in bits_range:
        # Inject noise
        noise_norm_sq, layer_norm_sq = injector.inject_noise(
            layer_name, module, bits
        )

        # Measure PPL
        noisy_ppl = evaluator.evaluate_batched(samples, verbose=False)
        ppl_increase = noisy_ppl - baseline_ppl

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

        print(f"  {bits}-bit: ΔPPL={ppl_increase:.4f}")
```

**Time estimate**: ~1-2 minutes per layer on GPU, ~5-10 minutes on CPU.

### Step 6: Solve for Alpha Values

```python
# Solve for alpha values
alpha_values = solver.solve_alpha_all_layers()

# Display results
print("\nTop 10 most sensitive layers:")
for name, alpha in solver.get_top_sensitive_layers(10):
    print(f"  {name}: α={alpha:.6e}")

# Save results
solver.save_alpha_values("alpha_values.json")
```

### Step 7: Find Optimal Bitwidth Assignment

```python
from higgs_quantization import KnapsackSolver

# Get layer sizes
layer_sizes = {
    name: handler.layer_metadata[name]['num_parameters']
    for name in alpha_values.keys()
}

# Create solver
knapsack = KnapsackSolver(
    alpha_values=alpha_values,
    layer_sizes=layer_sizes,
    bits_choices=[3, 4, 5, 6, 8]
)

# Solve for 4-bit average
assignment = knapsack.solve(target_avg_bits=4.0)

# Evaluate
metrics = knapsack.evaluate_assignment(assignment)

print(f"\nResults:")
print(f"  Average bits: {metrics['avg_bits']:.3f}")
print(f"  Expected cost: {metrics['total_cost']:.4e}")
print(f"  Distribution: {metrics['bitwidth_distribution']}")

# Save
knapsack.save_assignment(assignment, "assignment_4bit.json")
```

## Advanced Usage

### Using Different Calibration Datasets

```python
# Use Fineweb (larger, more diverse)
calib = CalibrationDataset(
    tokenizer_name="meta-llama/Llama-2-7b-hf",
    dataset_name="HuggingFaceFW/fineweb",
    num_samples=500,
    max_length=4096
)

# Use custom dataset
from datasets import load_dataset
custom_data = load_dataset("your/dataset", split="train")
# Process and use with PerplexityEvaluator
```

### Filtering Specific Layers

```python
# Only quantize attention layers
linear_layers = handler.extract_linear_layers(
    include_patterns=['q_proj', 'k_proj', 'v_proj', 'o_proj']
)

# Exclude embeddings and output head
linear_layers = handler.extract_linear_layers(
    exclude_patterns=['embed', 'lm_head', 'wte', 'wpe']
)
```

### Working with MoE Models

```python
# Load Mixtral
handler = ModelHandler("mistralai/Mixtral-8x7B-v0.1")
model = handler.load_model()

# Extract all layers (including experts)
linear_layers = handler.extract_linear_layers()

# Group experts
moe_groups = handler.group_moe_experts()

print(f"MoE groups: {len(moe_groups)}")
for base, experts in moe_groups.items():
    print(f"  {base}: {len(experts)} experts")

# All experts in a group will get the same bitwidth automatically
```

### Greedy vs Dynamic Programming

```python
# For large models, greedy is faster
greedy_assignment = knapsack.solve_greedy(target_avg_bits=4.0)

# DP is optimal but slower
dp_assignment = knapsack.solve(target_avg_bits=4.0, allow_mixed=True)

# Compare
greedy_metrics = knapsack.evaluate_assignment(greedy_assignment)
dp_metrics = knapsack.evaluate_assignment(dp_assignment)

print(f"Greedy cost: {greedy_metrics['total_cost']:.4e}")
print(f"DP cost: {dp_metrics['total_cost']:.4e}")
print(f"Improvement: {(greedy_metrics['total_cost'] - dp_metrics['total_cost']) / greedy_metrics['total_cost'] * 100:.1f}%")
```

### Custom Bitwidth Choices

```python
# Test only specific bitwidths
knapsack = KnapsackSolver(
    alpha_values=alpha_values,
    layer_sizes=layer_sizes,
    bits_choices=[2, 4, 8, 16]  # Custom choices
)
```

### Parallel Layer Testing

For large models where single-layer PPL impact is small:

```python
# Inject noise into multiple layers simultaneously
layer_specs = [
    ("layer1", module1, 4),
    ("layer2", module2, 4),
    ("layer3", module3, 4),
]

with injector.temporary_noise(layer_specs):
    # Measure joint PPL impact
    noisy_ppl = evaluator.evaluate_batched(samples)
    ppl_increase = noisy_ppl - baseline_ppl

# Use joint regression to solve for all alphas
alpha_values = solver.solve_alpha_joint()
```

## Troubleshooting

### Issue: Out of Memory

**Solution**: Use smaller batch size or offload to CPU:

```python
evaluator = PerplexityEvaluator(model, tokenizer)
ppl = evaluator.evaluate_batched(samples, batch_size=1)  # Reduce batch size

# Or use device_map for offloading
handler = ModelHandler("large-model")
model = handler.load_model(device_map="balanced")  # Spread across GPUs/CPU
```

### Issue: PPL Increases are Too Small

**Solution**: Use more layers jointly or longer calibration:

```python
# Test multiple layers at once
# OR
# Increase calibration samples
calib = CalibrationDataset(num_samples=500)  # More samples
```

### Issue: Alpha Values are Negative

**Solution**: Use non-negative least squares:

```python
alpha_values = solver.solve_alpha_joint()  # Uses NNLS internally
```

### Issue: Knapsack Takes Too Long

**Solution**: Use greedy algorithm or coarser budget:

```python
assignment = knapsack.solve_greedy(target_avg_bits=4.0)
```

### Issue: Import Errors

**Solution**: Reinstall dependencies:

```bash
pip install -e . --force-reinstall
```

## Best Practices

1. **Start Small**: Test on GPT-2 or small models first
2. **Use Sufficient Calibration**: 100-500 samples is good
3. **Monitor PPL**: Baseline should match published numbers
4. **Check Alpha Distribution**: Most layers should have similar α
5. **Validate Assignment**: Test that assignment meets budget
6. **Save Intermediate Results**: Always save alpha values and measurements

## Example Workflow

Complete workflow for Llama-2-7B:

```bash
# 1. Calibrate (takes ~1-2 hours on A100)
python scripts/calibrate_alphas.py \
    --model_name meta-llama/Llama-2-7b-hf \
    --num_samples 200 \
    --bits_range 3 4 5 6 8 \
    --output_dir ./outputs/llama2-7b \
    --save_measurements

# 2. Solve for 4-bit average
python scripts/solve_assignment.py \
    --alpha_file ./outputs/llama2-7b/alpha_values.json \
    --metadata_file ./outputs/llama2-7b/layer_metadata.json \
    --target_avg_bits 4.0 \
    --output_file ./outputs/llama2-7b/assignment_4bit.json

# 3. Solve for 3-bit average
python scripts/solve_assignment.py \
    --alpha_file ./outputs/llama2-7b/alpha_values.json \
    --metadata_file ./outputs/llama2-7b/layer_metadata.json \
    --target_avg_bits 3.0 \
    --output_file ./outputs/llama2-7b/assignment_3bit.json

# 4. Compare assignments
python -c "
import json
with open('./outputs/llama2-7b/assignment_4bit.json') as f:
    a4 = json.load(f)
with open('./outputs/llama2-7b/assignment_3bit.json') as f:
    a3 = json.load(f)
print('4-bit cost:', a4['metrics']['total_cost'])
print('3-bit cost:', a3['metrics']['total_cost'])
print('Cost ratio:', a3['metrics']['total_cost'] / a4['metrics']['total_cost'])
"
```

## Next Steps

- Implement actual quantization using the bitwidth assignments
- Integrate with quantization kernels (e.g., GPTQ, AWQ)
- Benchmark inference speed and memory usage
- Fine-tune quantized models
- Explore mixed-precision inference

## Support

For issues, questions, or contributions:
- GitHub Issues: https://github.com/yourusername/higgs-quantization/issues
- Documentation: See README.md and ALGORITHM.md

Happy quantizing! 🚀
