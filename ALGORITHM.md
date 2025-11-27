# HIGGS Algorithm Implementation Details

## Overview

This document provides detailed information about the HIGGS algorithm implementation, including the mathematical foundations, algorithmic steps, and implementation choices.

## The Linearity Theorem

### Mathematical Foundation

The core of the HIGGS approach is the **Linearity Theorem**, which establishes a relationship between layer-wise quantization error and model perplexity increase.

**Theorem**: For small perturbations (quantization noise), the increase in perplexity is approximately linear in the layer-wise squared L2 reconstruction error:

```
ΔPPℓ ≈ Σ_ℓ (α_ℓ × ||noise_ℓ||²)
```

where:
- `ΔPPℓ` is the perplexity increase from baseline
- `α_ℓ` is the sensitivity coefficient for layer ℓ
- `||noise_ℓ||²` is the squared L2 norm of the quantization noise in layer ℓ

### Validity Range

The linearity approximation holds when:
1. Quantization noise is small relative to weight magnitudes (high precision)
2. The noise is approximately Gaussian (achieved via Hadamard preprocessing)
3. The model operates in a regime where perturbations don't drastically change the output distribution

In practice, this is valid for bitwidths ≥ 3 and appropriate noise injection.

## Algorithm Steps

### Step 1: Noise Injection

To simulate quantization without actually quantizing:

1. **Compute noise standard deviation** for target bitwidth `b`:
   ```
   σ_noise(b) ≈ σ_weights / (2^b × k)
   ```
   where `k` is a calibration constant (typically 0.3-0.7)

2. **Generate Gaussian noise**:
   ```
   noise ~ N(0, σ_noise²)
   ```

3. **Add noise to weights**:
   ```
   W_noisy = W_original + noise
   ```

4. **Measure PPL** with noisy weights

5. **Revert to original weights**:
   ```
   W = W_original
   ```

**Implementation**: See `higgs_quantization/noise_injection.py`

### Step 2: Hadamard Preprocessing

Apply Hadamard transformation to make weights approximately Gaussian:

```
W_transformed = H × W
```

where `H` is a Hadamard matrix (orthogonal).

**Properties**:
- Fast Walsh-Hadamard Transform: O(n log n)
- Preserves L2 norm: ||H×W|| = ||W||
- Increases incoherence (makes distribution more Gaussian)

**Implementation**: See `apply_hadamard_transform()` in `quantization_utils.py`

### Step 3: Alpha Calibration

For each layer ℓ, collect measurements at different bitwidths:

```
{(noise_norm_sq₁, ΔPPℓ₁), (noise_norm_sq₂, ΔPPℓ₂), ..., (noise_norm_sqₙ, ΔPPℓₙ)}
```

Perform linear regression to find α_ℓ:

```
min_α Σᵢ (ΔPPℓᵢ - α × noise_norm_sqᵢ)²
```

**Two approaches**:

1. **Independent regression** (per-layer):
   - Fit each layer separately
   - Requires multiple bitwidth measurements per layer
   - More robust to noise

2. **Joint regression** (multi-layer):
   - Solve system: `ΔPPℓ = Σ_ℓ (α_ℓ × noise_norm_sqᵢ,ℓ)`
   - Use non-negative least squares (NNLS)
   - Better when single-layer impact is small

**Implementation**: See `AlphaSolver` in `alpha_solver.py`

### Step 4: Knapsack Formulation

Given α values, find optimal bitwidth assignment:

**Objective**:
```
minimize:   Σ_ℓ (α_ℓ × noise_ℓ²(bitsᵢ))
subject to: Σ_ℓ (paramsᵢ × bitsᵢ) ≤ B
            bitsᵢ ∈ {3, 4, 5, 6, 8}
```

where:
- `noise_ℓ²(bits)` is the expected squared noise for layer ℓ at bitwidth `bits`
- `paramsᵢ` is the number of parameters in layer ℓ
- `B` is the total bit budget

**Noise Model**:
```
noise²(b) = C × 2^(-2b)
```

where `C` is a layer-specific constant.

### Step 5: Dynamic Programming Solution

Use DP to solve the knapsack problem:

**State**:
```
dp[i][budget] = minimum cost using first i layers with bit budget
```

**Recurrence**:
```
dp[i][budget] = min over bits ∈ choices:
    dp[i-1][budget - params[i] × bits] + cost[i][bits]
```

where `cost[i][bits] = α[i] × noise²[i](bits)`

**Complexity**: O(n × layers × budget)

**Implementation**: See `KnapsackSolver._solve_dp()` in `knapsack.py`

### Step 6: Greedy Alternative

For very large models, use a greedy approximation:

1. Sort layers by sensitivity (α value)
2. Start with minimum bitwidth for all layers
3. Greedily increase bitwidth for most sensitive layers
4. Stop when budget is exhausted

**Complexity**: O(n × log n)

**Implementation**: See `KnapsackSolver.solve_greedy()` in `knapsack.py`

## Key Implementation Details

### Perplexity Computation

Perplexity is computed as:

```
PPℓ = exp(average_cross_entropy_loss)
```

For a dataset with N tokens:
```
PPℓ = exp((1/N) × Σᵢ -log P(tokenᵢ | context))
```

**Implementation**:
```python
# Compute cross-entropy loss
outputs = model(input_ids, labels=input_ids)
loss = outputs.loss  # Average cross-entropy

# Convert to perplexity
ppl = math.exp(loss)
```

See `PerplexityEvaluator.evaluate_batched()` in `calibration.py`

### Noise Norm Computation

The squared L2 norm of noise:

```
||noise||² = Σᵢ noise[i]²
```

**Implementation**:
```python
noise_norm_sq = torch.sum(noise ** 2).item()
```

This is used as the independent variable in alpha regression.

### Layer Type Handling

Different layer types are handled uniformly:
- **Attention**: Q, K, V, O projections
- **MLP**: Gate, Up, Down projections
- **MoE**: All experts in same layer get same bitwidth

**MoE Grouping**:
```python
# All experts in layer L are quantized together
for expert in moe_layer.experts:
    assign_bitwidth(expert, bits[L])
```

This ensures efficiency while maintaining model quality.

### Calibration Data

Use a small calibration set:
- **Size**: 100-1000 sequences
- **Source**: Representative of target domain (e.g., Fineweb)
- **Length**: 512-2048 tokens per sequence

**Why it works**: The linearity theorem holds across data distributions, so a small representative set is sufficient.

## Numerical Stability

### Dealing with Small Alpha Values

Some layers may have very small α values (< 1e-8). Handle this by:

1. **Thresholding**: Set α = 0 if below threshold
2. **Regularization**: Add small L2 penalty to regression
3. **Relative scaling**: Normalize by maximum α

### Avoiding Overflow in Knapsack

For large models, the bit budget can be very large (> 10^9). Solutions:

1. **Scaling**: Divide all costs and budgets by a constant
2. **Approximate DP**: Use coarse-grained budget steps
3. **Greedy fallback**: Use greedy for very large budgets

## Validation and Testing

### Sanity Checks

1. **Alpha positivity**: All α values should be ≥ 0
2. **Budget feasibility**: Solution should meet budget constraint
3. **PPL prediction**: Predicted PPL should match measured PPL

### Testing Strategy

```python
# Test 1: Verify noise injection is reversible
inject_noise(layer, bits=4)
remove_noise(layer)
assert weights_equal(layer.weight, original_weight)

# Test 2: Verify alpha regression
predicted_ppl = sum(alpha[l] * noise_norm_sq[l] for l in layers)
assert abs(predicted_ppl - measured_ppl) < tolerance

# Test 3: Verify knapsack solution
actual_budget = sum(params[l] * assignment[l] for l in layers)
assert actual_budget <= target_budget
```

## Performance Optimizations

### Batched PPL Evaluation

Evaluate multiple samples in parallel:
```python
# Instead of:
for sample in samples:
    ppl += evaluate(sample)

# Use:
ppl = evaluate_batched(samples, batch_size=8)
```

Speedup: ~5-10x

### Layer Grouping

For large models, test multiple layers simultaneously:
```python
# Inject noise into layers 0-3 together
inject_noise_multiple_layers([
    (layer0, bits0),
    (layer1, bits1),
    (layer2, bits2),
    (layer3, bits3)
])

# Measure joint PPL impact
# Solve joint regression for all 4 alpha values
```

### Caching

Cache baseline PPL and layer norms:
```python
baseline_ppl = evaluate(model, samples)  # Compute once
layer_norms = {name: torch.norm(module.weight)**2
               for name, module in layers.items()}  # Compute once
```

## Extensions and Future Work

### Mixed-Precision Inference

After finding optimal assignment, implement actual quantization:
```python
for layer, bits in assignment.items():
    quantize_layer(layer, bits)
```

### Dynamic Bitwidth Selection

Adjust bitwidths based on input:
```python
if is_important_token(token):
    use_higher_precision()
```

### Per-Channel Quantization

Extend to per-channel (instead of per-layer) bitwidth assignment.

### Activation Quantization

Apply similar approach to activation quantization.

## References

1. **HIGGS Paper**: "Pushing the Limits of Large Language Model Quantization via the Linearity Theorem" (arXiv:2411.17525)
2. **Knapsack DP**: Classic algorithm for 0/1 knapsack problem
3. **Hadamard Transform**: Fast Walsh-Hadamard Transform (FWHT)
4. **Lloyd-Max Quantization**: MSE-optimal quantization for Gaussian sources
