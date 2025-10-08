"""
Boolformer AlphaZero Model.

Simplified model for Gumbel AlphaZero - no dynamics model needed.
Only representation network (encoder) + prediction heads (policy + value).
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple
from transformers import BertModel, BertConfig, GPT2Config
from ding.utils import MODEL_REGISTRY, SequenceType


@MODEL_REGISTRY.register('BoolformerAlphaZeroModel')
class BoolformerAlphaZeroModel(nn.Module):
    """
    Boolformer model for AlphaZero.

    Uses true environment simulator during MCTS, so no dynamics model needed.
    Only needs:
    - Representation: Encode truth table + current formula → state embedding
    - Policy head: state embedding → action logits
    - Value head: state embedding → value estimate
    """

    def __init__(
        self,
        observation_shape: SequenceType = (20,),  # Max formula length
        action_space_size: int = 11,  # SOS + EOS + PAD + 8 vocab tokens
        num_variables: int = 10,
        max_formula_length: int = 20,
        d_model: int = 128,
        encoder_layers: int = 1,
        encoder_heads: int = 4,
        value_support_size: int = 1,  # Scalar value (not categorical)
        **kwargs
    ):
        super().__init__()

        self.observation_shape = observation_shape
        self.action_space_size = action_space_size
        self.num_variables = num_variables
        self.max_formula_length = max_formula_length
        self.d_model = d_model
        self.value_support_size = value_support_size

        # Truth table encoder (BERT) - encodes the target function
        # Input: truth table [batch, num_entries, num_variables+1]
        # Output: encoded representation [batch, num_entries, d_model]
        encoder_config = BertConfig(
            vocab_size=2,  # Binary values {0, 1}
            hidden_size=d_model,
            num_hidden_layers=encoder_layers,
            num_attention_heads=encoder_heads,
            intermediate_size=d_model * 2,
            max_position_embeddings=2**num_variables,  # Max truth table entries
            type_vocab_size=2,
        )
        self.truth_table_encoder = BertModel(encoder_config)

        # Formula token embedding
        self.formula_embedding = nn.Embedding(action_space_size, d_model)

        # Representation network: Combines truth table encoding + current formula
        # Uses cross-attention: formula queries, truth table keys/values
        self.formula_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=encoder_heads,
                dim_feedforward=d_model * 2,
                batch_first=True
            ),
            num_layers=1
        )

        # Policy head: predicts next token logits
        self.policy_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, action_space_size)
        )

        # Value head: predicts state value
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, value_support_size),
            nn.Tanh()  # Value in [-1, 1]
        )

    def representation(self, observation: torch.Tensor) -> torch.Tensor:
        """
        Encode observation into state representation.

        Args:
            observation: [batch, max_formula_length] - current formula tokens

        Returns:
            state_embedding: [batch, d_model] - encoded state
        """
        batch_size = observation.shape[0]
        device = observation.device

        # TODO: Need to also input truth table somehow
        # For now, just encode formula tokens
        # In full implementation, would need to pass truth table separately

        # Embed formula tokens
        formula_tokens = observation.long()
        formula_emb = self.formula_embedding(formula_tokens)  # [batch, seq_len, d_model]

        # Encode formula
        formula_encoded = self.formula_encoder(formula_emb)  # [batch, seq_len, d_model]

        # Pool: take last non-padding token
        # For now, just use mean pooling
        state_embedding = formula_encoded.mean(dim=1)  # [batch, d_model]

        return state_embedding

    def forward(self, observation: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for AlphaZero.

        Args:
            observation: [batch, max_formula_length] - current formula tokens

        Returns:
            policy_logits: [batch, action_space_size]
            value: [batch, 1]
        """
        # Encode state
        state_embedding = self.representation(observation)  # [batch, d_model]

        # Predict policy and value
        policy_logits = self.policy_head(state_embedding)  # [batch, action_space_size]
        value = self.value_head(state_embedding)  # [batch, value_support_size]

        return policy_logits, value

    def compute_policy_value(self, observation: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute policy probabilities and value (for MCTS).

        Args:
            observation: [batch, max_formula_length]

        Returns:
            policy_probs: [batch, action_space_size] - action probabilities
            value: [batch, 1]
        """
        policy_logits, value = self.forward(observation)
        policy_probs = torch.softmax(policy_logits, dim=-1)
        return policy_probs, value
