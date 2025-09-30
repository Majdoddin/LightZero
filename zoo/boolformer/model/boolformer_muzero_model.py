"""
Boolformer MuZero Model

Extends TransformerModel to add MuZero interface (initial_inference, recurrent_inference).
Encoder outputs flow through MCTS alongside formula tokens.
"""

from dataclasses import dataclass
import torch
import torch.nn as nn
from ding.utils import MODEL_REGISTRY

# Import Boolformer components
import sys
import os
boolformer_path = os.path.join(os.path.dirname(__file__), '../../../../..')
sys.path.insert(0, boolformer_path)

from src.transformer.TransformerModel import TransformerModel
from src.formula import Vocabulary
from src.ConfigClasses import ConfigTransformer


@dataclass
class BoolformerMZNetworkOutput:
    """
    Extended MuZero network output for Boolformer.
    Adds encoder_outputs field that flows through MCTS.
    """
    value: torch.Tensor         # [batch_size] - estimated value
    reward: torch.Tensor        # [batch_size] - reward
    policy_logits: torch.Tensor # [batch_size, vocab_size] - next token distribution
    latent_state: torch.Tensor  # [batch_size, num_tokens] - formula tokens so far
    encoder_outputs: torch.Tensor  # [batch_size, seq_len, hidden_dim] - encoded truth tables


@MODEL_REGISTRY.register('BoolformerMuZeroModel')
class BoolformerMuZeroModel(TransformerModel):
    """
    MuZero model for Boolformer formula generation.

    Extends TransformerModel to add MuZero-compatible inference methods.
    """

    def __init__(
        self,
        config: ConfigTransformer,
        input_vocab: Vocabulary,
        output_vocab: Vocabulary,
        **kwargs
    ):
        """
        Initialize Boolformer MuZero model.

        Args:
            config: Transformer configuration
            input_vocab: Vocabulary for input (truth table tokens)
            output_vocab: Vocabulary for output (formula tokens)
        """
        # Initialize parent TransformerModel
        super().__init__(config, input_vocab, output_vocab)

        # Add value head for MuZero
        self.value_head = nn.Sequential(
            nn.Linear(self.d_model, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Tanh()  # Value in [-1, 1]
        )

    def initial_inference(self, observation: torch.Tensor) -> BoolformerMZNetworkOutput:
        """
        Initial inference: encode truth table.

        Called once at the start of each MCTS search.

        Args:
            observation: [batch_size, num_entries, entry_dim] truth table

        Returns:
            BoolformerMZNetworkOutput with encoded truth table and initial state
        """
        batch_size = observation.shape[0]
        device = observation.device

        # Encode truth table using parent's encoder
        src_emb = self.src_input_emb(observation)  # [batch, num_entries, entry_dim, d_embed]
        src_emb = src_emb.reshape(batch_size, observation.shape[1], -1)
        src_emb = self.dim_reduce(src_emb)  # [batch, num_entries, d_model]
        encoder_outputs = self.encoder(src_emb)  # [batch, num_entries, d_model]

        # Initial state: SOS token
        sos_id = self.output_vocab.token_to_id.get("<SOS>", 0)
        latent_state = torch.full((batch_size, 1), sos_id, dtype=torch.long, device=device)

        # Predict first token
        policy_logits, value = self._predict_next_token(latent_state, encoder_outputs)

        return BoolformerMZNetworkOutput(
            value=value.squeeze(-1),
            reward=torch.zeros(batch_size, device=device),
            policy_logits=policy_logits,
            latent_state=latent_state,
            encoder_outputs=encoder_outputs
        )

    def recurrent_inference(
        self,
        latent_state: torch.Tensor,
        encoder_outputs: torch.Tensor,
        action: torch.Tensor
    ) -> BoolformerMZNetworkOutput:
        """
        Recurrent inference: append token and predict next.

        Called during MCTS to expand nodes.

        Args:
            latent_state: [batch_size, seq_len] formula tokens
            encoder_outputs: [batch_size, num_entries, d_model] encoded truth table
            action: [batch_size] next token to append

        Returns:
            BoolformerMZNetworkOutput with updated formula
        """
        device = latent_state.device
        batch_size = latent_state.shape[0]

        # Append action token
        next_latent_state = torch.cat([latent_state, action.unsqueeze(1)], dim=1)

        # Compute reward (TODO: check formula correctness)
        reward = torch.zeros(batch_size, device=device)

        # Predict next token
        policy_logits, value = self._predict_next_token(next_latent_state, encoder_outputs)

        return BoolformerMZNetworkOutput(
            value=value.squeeze(-1),
            reward=reward,
            policy_logits=policy_logits,
            latent_state=next_latent_state,
            encoder_outputs=encoder_outputs  # Pass through unchanged
        )

    def _predict_next_token(
        self,
        formula_tokens: torch.Tensor,
        encoder_outputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Predict next token and value using decoder.

        Args:
            formula_tokens: [batch_size, seq_len]
            encoder_outputs: [batch_size, num_entries, d_model]

        Returns:
            policy_logits: [batch_size, vocab_size]
            value: [batch_size, 1]
        """
        batch_size, seq_len = formula_tokens.shape

        # Embed with positional encoding
        tgt_emb = self.tgt_input_emb(formula_tokens)
        pos_ids = torch.arange(seq_len, device=formula_tokens.device)[None, :]
        tgt = tgt_emb + self.tgt_position_emb(pos_ids)
        tgt = tgt.float()

        # Get causal mask
        tgt_mask = self.get_mask(seq_len) if seq_len > 0 else None

        # Decode with cross-attention
        decoder_output = self.decoder(
            tgt=tgt,
            memory=encoder_outputs,
            tgt_mask=tgt_mask,
            tgt_is_causal=True
        )

        # Get last hidden state
        last_hidden = decoder_output[:, -1, :]

        # Compute policy and value
        policy_logits = self.output_layer(last_hidden)
        value = self.value_head(last_hidden)

        return policy_logits, value
