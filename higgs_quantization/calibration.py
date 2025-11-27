"""
Calibration dataset handling and perplexity evaluation.

This module provides utilities for loading calibration datasets
and measuring perplexity (PPL) for quantization sensitivity analysis.
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer
from datasets import load_dataset
from typing import List, Dict, Optional, Tuple
import logging
from tqdm import tqdm
import math

logger = logging.getLogger(__name__)


class CalibrationDataset:
    """
    Handles loading and preparation of calibration datasets.
    """

    def __init__(
        self,
        tokenizer_name: str,
        dataset_name: str = "HuggingFaceFW/fineweb",
        dataset_split: str = "train",
        max_length: int = 2048,
        num_samples: int = 100,
        trust_remote_code: bool = True
    ):
        """
        Initialize calibration dataset.

        Args:
            tokenizer_name: HuggingFace tokenizer name
            dataset_name: Dataset name (default: fineweb)
            dataset_split: Dataset split to use
            max_length: Maximum sequence length
            num_samples: Number of calibration samples
            trust_remote_code: Whether to trust remote code
        """
        self.tokenizer_name = tokenizer_name
        self.dataset_name = dataset_name
        self.dataset_split = dataset_split
        self.max_length = max_length
        self.num_samples = num_samples
        self.trust_remote_code = trust_remote_code

        self.tokenizer = None
        self.samples: List[Dict[str, torch.Tensor]] = []

    def load_tokenizer(self) -> AutoTokenizer:
        """Load tokenizer."""
        logger.info(f"Loading tokenizer: {self.tokenizer_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.tokenizer_name,
            trust_remote_code=self.trust_remote_code
        )

        # Set padding token if not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        return self.tokenizer

    def load_dataset(self) -> List[Dict[str, torch.Tensor]]:
        """
        Load and prepare calibration dataset.

        Returns:
            List of tokenized samples
        """
        if self.tokenizer is None:
            self.load_tokenizer()

        logger.info(f"Loading dataset: {self.dataset_name}")

        # Load dataset
        try:
            # For fineweb, use streaming mode
            if "fineweb" in self.dataset_name.lower():
                dataset = load_dataset(
                    self.dataset_name,
                    name="sample-10BT",  # Use smaller sample
                    split=self.dataset_split,
                    streaming=True,
                    trust_remote_code=self.trust_remote_code
                )
            else:
                dataset = load_dataset(
                    self.dataset_name,
                    split=self.dataset_split,
                    trust_remote_code=self.trust_remote_code
                )
        except Exception as e:
            logger.warning(f"Failed to load {self.dataset_name}: {e}")
            logger.info("Falling back to wikitext dataset")
            dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")

        # Prepare samples
        self.samples = []
        count = 0

        logger.info(f"Preparing {self.num_samples} calibration samples...")

        for item in dataset:
            # Get text
            text = item.get('text', '') or item.get('content', '')

            if len(text.strip()) < 100:  # Skip very short texts
                continue

            # Tokenize
            tokens = self.tokenizer(
                text,
                return_tensors="pt",
                max_length=self.max_length,
                truncation=True,
                padding=False
            )

            # Only keep samples with sufficient length
            if tokens['input_ids'].shape[1] >= 512:
                self.samples.append({
                    'input_ids': tokens['input_ids'],
                    'attention_mask': tokens.get('attention_mask', None)
                })

                count += 1
                if count >= self.num_samples:
                    break

        logger.info(f"Loaded {len(self.samples)} calibration samples")
        return self.samples

    def get_batch(self, batch_size: int = 1) -> List[Dict[str, torch.Tensor]]:
        """
        Get a batch of samples.

        Args:
            batch_size: Number of samples per batch

        Returns:
            List of batched samples
        """
        if not self.samples:
            self.load_dataset()

        batches = []
        for i in range(0, len(self.samples), batch_size):
            batch = self.samples[i:i+batch_size]
            batches.append(batch)

        return batches


class PerplexityEvaluator:
    """
    Evaluates perplexity on calibration data.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: AutoTokenizer,
        device: Optional[torch.device] = None
    ):
        """
        Initialize perplexity evaluator.

        Args:
            model: Language model
            tokenizer: Tokenizer
            device: Device to use
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or next(model.parameters()).device

    @torch.no_grad()
    def evaluate(
        self,
        samples: List[Dict[str, torch.Tensor]],
        batch_size: int = 1,
        verbose: bool = True
    ) -> float:
        """
        Evaluate perplexity on samples.

        Args:
            samples: List of tokenized samples
            batch_size: Batch size for evaluation
            verbose: Whether to show progress bar

        Returns:
            Perplexity value
        """
        self.model.eval()

        total_loss = 0.0
        total_tokens = 0

        iterator = tqdm(samples, desc="Evaluating PPL") if verbose else samples

        for sample in iterator:
            # Move to device
            input_ids = sample['input_ids'].to(self.device)

            # Skip very short sequences
            if input_ids.shape[1] < 2:
                continue

            # Forward pass
            try:
                outputs = self.model(input_ids, labels=input_ids)
                loss = outputs.loss

                # Accumulate loss
                num_tokens = (input_ids != self.tokenizer.pad_token_id).sum().item()
                total_loss += loss.item() * num_tokens
                total_tokens += num_tokens

            except Exception as e:
                logger.warning(f"Error evaluating sample: {e}")
                continue

        # Compute perplexity
        if total_tokens == 0:
            return float('inf')

        avg_loss = total_loss / total_tokens
        perplexity = math.exp(avg_loss)

        return perplexity

    @torch.no_grad()
    def evaluate_batched(
        self,
        samples: List[Dict[str, torch.Tensor]],
        batch_size: int = 4,
        verbose: bool = True
    ) -> float:
        """
        Evaluate perplexity with batching (more efficient).

        Args:
            samples: List of tokenized samples
            batch_size: Batch size
            verbose: Whether to show progress bar

        Returns:
            Perplexity value
        """
        self.model.eval()

        total_loss = 0.0
        total_tokens = 0

        # Create batches
        num_batches = (len(samples) + batch_size - 1) // batch_size

        iterator = range(num_batches)
        if verbose:
            iterator = tqdm(iterator, desc="Evaluating PPL")

        for i in iterator:
            batch_samples = samples[i * batch_size:(i + 1) * batch_size]

            # Get max length in batch
            max_len = max(s['input_ids'].shape[1] for s in batch_samples)

            # Pad sequences
            input_ids_list = []
            attention_mask_list = []

            for sample in batch_samples:
                input_ids = sample['input_ids']
                seq_len = input_ids.shape[1]

                # Pad to max length
                if seq_len < max_len:
                    padding = torch.full(
                        (1, max_len - seq_len),
                        self.tokenizer.pad_token_id,
                        dtype=input_ids.dtype
                    )
                    input_ids = torch.cat([input_ids, padding], dim=1)

                    # Create attention mask
                    attention_mask = torch.cat([
                        torch.ones(1, seq_len, dtype=torch.long),
                        torch.zeros(1, max_len - seq_len, dtype=torch.long)
                    ], dim=1)
                else:
                    attention_mask = torch.ones_like(input_ids)

                input_ids_list.append(input_ids)
                attention_mask_list.append(attention_mask)

            # Stack into batch
            input_ids_batch = torch.cat(input_ids_list, dim=0).to(self.device)
            attention_mask_batch = torch.cat(attention_mask_list, dim=0).to(self.device)

            # Forward pass
            try:
                outputs = self.model(
                    input_ids_batch,
                    attention_mask=attention_mask_batch,
                    labels=input_ids_batch
                )
                loss = outputs.loss

                # Accumulate loss (weighted by number of non-pad tokens)
                num_tokens = attention_mask_batch.sum().item()
                total_loss += loss.item() * num_tokens
                total_tokens += num_tokens

            except Exception as e:
                logger.warning(f"Error evaluating batch {i}: {e}")
                continue

        # Compute perplexity
        if total_tokens == 0:
            return float('inf')

        avg_loss = total_loss / total_tokens
        perplexity = math.exp(avg_loss)

        return perplexity

    def measure_ppl_delta(
        self,
        baseline_ppl: float,
        noisy_ppl: float
    ) -> float:
        """
        Compute the change in perplexity.

        Args:
            baseline_ppl: Baseline perplexity (no noise)
            noisy_ppl: Perplexity with noise

        Returns:
            Delta PPL (absolute increase)
        """
        return noisy_ppl - baseline_ppl
