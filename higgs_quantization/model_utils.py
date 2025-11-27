"""
Model utilities for handling HuggingFace models and extracting layers.

This module provides utilities for loading models from HuggingFace,
extracting linear layers, and handling both dense and MoE architectures.
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoConfig
from typing import Dict, List, Tuple, Optional, Any
import logging

logger = logging.getLogger(__name__)


class ModelHandler:
    """
    Handles model loading and layer management for quantization.
    """

    def __init__(
        self,
        model_name: str,
        device: Optional[torch.device] = None,
        torch_dtype: torch.dtype = torch.float16,
        trust_remote_code: bool = True
    ):
        """
        Initialize the model handler.

        Args:
            model_name: HuggingFace model name or path
            device: Device to load model on
            torch_dtype: Data type for model weights
            trust_remote_code: Whether to trust remote code
        """
        self.model_name = model_name
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.torch_dtype = torch_dtype
        self.trust_remote_code = trust_remote_code

        self.model = None
        self.config = None
        self.linear_layers: Dict[str, nn.Module] = {}
        self.layer_metadata: Dict[str, Dict[str, Any]] = {}

    def load_model(self, device_map: str = "auto") -> nn.Module:
        """
        Load model from HuggingFace.

        Args:
            device_map: Device map for model loading

        Returns:
            Loaded model
        """
        logger.info(f"Loading model: {self.model_name}")

        self.config = AutoConfig.from_pretrained(
            self.model_name,
            trust_remote_code=self.trust_remote_code
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            config=self.config,
            torch_dtype=self.torch_dtype,
            device_map=device_map,
            trust_remote_code=self.trust_remote_code
        )

        logger.info(f"Model loaded successfully on device_map={device_map}")
        return self.model

    def extract_linear_layers(
        self,
        include_patterns: Optional[List[str]] = None,
        exclude_patterns: Optional[List[str]] = None
    ) -> Dict[str, nn.Module]:
        """
        Extract all linear layers from the model.

        Args:
            include_patterns: Patterns to include (e.g., ['q_proj', 'k_proj'])
            exclude_patterns: Patterns to exclude (e.g., ['lm_head'])

        Returns:
            Dictionary mapping layer names to modules
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        self.linear_layers = {}
        self.layer_metadata = {}

        # Default patterns if none provided
        if include_patterns is None:
            include_patterns = []

        if exclude_patterns is None:
            exclude_patterns = ['lm_head', 'embed']

        # Extract all linear layers
        for name, module in self.model.named_modules():
            # Check if it's a linear layer
            if isinstance(module, nn.Linear):
                # Apply include/exclude filters
                if include_patterns and not any(p in name for p in include_patterns):
                    continue

                if any(p in name for p in exclude_patterns):
                    continue

                # Add to dictionary
                self.linear_layers[name] = module

                # Extract metadata
                self.layer_metadata[name] = {
                    'in_features': module.in_features,
                    'out_features': module.out_features,
                    'has_bias': module.bias is not None,
                    'num_parameters': module.weight.numel(),
                    'layer_type': self._classify_layer_type(name)
                }

        logger.info(f"Extracted {len(self.linear_layers)} linear layers")

        # Check for MoE layers
        self._identify_moe_layers()

        return self.linear_layers

    def _classify_layer_type(self, name: str) -> str:
        """
        Classify the type of layer based on its name.

        Args:
            name: Layer name

        Returns:
            Layer type string
        """
        if 'q_proj' in name or 'query' in name:
            return 'attention_query'
        elif 'k_proj' in name or 'key' in name:
            return 'attention_key'
        elif 'v_proj' in name or 'value' in name:
            return 'attention_value'
        elif 'o_proj' in name or 'out_proj' in name or 'dense' in name:
            return 'attention_output'
        elif 'gate_proj' in name or 'w1' in name:
            return 'mlp_gate'
        elif 'up_proj' in name or 'w3' in name:
            return 'mlp_up'
        elif 'down_proj' in name or 'w2' in name:
            return 'mlp_down'
        elif 'mlp' in name or 'fc' in name:
            return 'mlp'
        elif 'expert' in name:
            return 'moe_expert'
        else:
            return 'other'

    def _identify_moe_layers(self):
        """
        Identify and group MoE (Mixture of Experts) layers.
        """
        # Check if model has MoE layers
        moe_layers = {}

        for name, metadata in self.layer_metadata.items():
            if metadata['layer_type'] == 'moe_expert':
                # Extract base layer name (without expert index)
                # Assuming format like: model.layers.0.experts.0.w1
                parts = name.split('.')

                # Find the expert index
                expert_idx = None
                base_parts = []

                for i, part in enumerate(parts):
                    if part.startswith('expert') or part.isdigit():
                        if i > 0 and 'expert' in parts[i-1]:
                            expert_idx = part
                            base_parts = parts[:i-1] + parts[i+1:]
                            break

                if expert_idx is not None:
                    base_name = '.'.join(base_parts)

                    if base_name not in moe_layers:
                        moe_layers[base_name] = []

                    moe_layers[base_name].append(name)

        # Add MoE information to metadata
        for base_name, expert_layers in moe_layers.items():
            for expert_layer in expert_layers:
                self.layer_metadata[expert_layer]['moe_base'] = base_name
                self.layer_metadata[expert_layer]['num_experts'] = len(expert_layers)

        if moe_layers:
            logger.info(f"Identified {len(moe_layers)} MoE layer groups")

        return moe_layers

    def group_layers_by_transformer_block(self) -> Dict[int, List[str]]:
        """
        Group layers by transformer block index.

        Returns:
            Dictionary mapping block indices to layer names
        """
        blocks = {}

        for name in self.linear_layers.keys():
            # Extract block index
            # Assuming format like: model.layers.0.attention.q_proj
            parts = name.split('.')

            block_idx = None
            for i, part in enumerate(parts):
                if part == 'layers' or part == 'layer':
                    if i + 1 < len(parts) and parts[i + 1].isdigit():
                        block_idx = int(parts[i + 1])
                        break

            if block_idx is not None:
                if block_idx not in blocks:
                    blocks[block_idx] = []
                blocks[block_idx].append(name)

        return blocks

    def group_moe_experts(self) -> Dict[str, List[str]]:
        """
        Group MoE expert layers by their base layer.

        Returns:
            Dictionary mapping base layer names to expert layer names
        """
        moe_groups = {}

        for name, metadata in self.layer_metadata.items():
            if 'moe_base' in metadata:
                base = metadata['moe_base']
                if base not in moe_groups:
                    moe_groups[base] = []
                moe_groups[base].append(name)

        return moe_groups

    def get_layer_info(self, layer_name: str) -> Dict[str, Any]:
        """
        Get information about a specific layer.

        Args:
            layer_name: Name of the layer

        Returns:
            Dictionary with layer information
        """
        if layer_name not in self.layer_metadata:
            raise ValueError(f"Layer {layer_name} not found")

        return self.layer_metadata[layer_name]

    def count_parameters(self, layer_names: Optional[List[str]] = None) -> int:
        """
        Count total parameters in specified layers.

        Args:
            layer_names: List of layer names, or None for all layers

        Returns:
            Total number of parameters
        """
        if layer_names is None:
            layer_names = list(self.linear_layers.keys())

        total = sum(
            self.layer_metadata[name]['num_parameters']
            for name in layer_names
            if name in self.layer_metadata
        )

        return total


def extract_linear_layers(
    model: nn.Module,
    include_patterns: Optional[List[str]] = None,
    exclude_patterns: Optional[List[str]] = None
) -> Dict[str, nn.Module]:
    """
    Standalone function to extract linear layers from a model.

    Args:
        model: PyTorch model
        include_patterns: Patterns to include
        exclude_patterns: Patterns to exclude

    Returns:
        Dictionary mapping layer names to modules
    """
    handler = ModelHandler(model_name="")
    handler.model = model
    return handler.extract_linear_layers(include_patterns, exclude_patterns)
