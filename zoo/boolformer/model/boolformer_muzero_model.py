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
        max_truth_table_size: int = 2048,
        **kwargs
    ):
        """
        Initialize Boolformer MuZero model.

        Args:
            config: Transformer configuration
            input_vocab: Vocabulary for input (truth table tokens)
            output_vocab: Vocabulary for output (formula tokens)
            max_truth_table_size: Maximum truth table size (for position embeddings)
        """
        # Store max size before calling super
        self.max_truth_table_size = max_truth_table_size

        # Initialize parent TransformerModel
        super().__init__(config, input_vocab, output_vocab)

        # Fix encoder position embeddings for longer sequences
        # BERT defaults to max_position_embeddings=512, but we need support for truth tables up to 1024 or 2048
        from transformers import BertConfig
        self.encoder.config.max_position_embeddings = max_truth_table_size
        # Reinitialize position embeddings with larger size
        self.encoder.embeddings.position_embeddings = nn.Embedding(max_truth_table_size, config.D_MODEL)
        # Register new buffer for position_ids
        self.encoder.embeddings.register_buffer(
            "position_ids",
            torch.arange(max_truth_table_size).expand((1, -1)),
            persistent=False
        )
        # Fix token_type_ids buffer size
        self.encoder.embeddings.register_buffer(
            "token_type_ids",
            torch.zeros((1, max_truth_table_size), dtype=torch.long),
            persistent=False
        )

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
            observation: [batch_size, num_entries, entry_dim] truth table (integer values)

        Returns:
            BoolformerMZNetworkOutput with encoded truth table and initial state
        """
        batch_size = observation.shape[0]
        device = observation.device

        # Encode truth table: embed + dim_reduce (following parent's forward() logic)
        # observation: [batch, num_entries, entry_dim] with integer values 0 or 1
        src_emb = self.src_input_emb(observation)  # [batch, num_entries, entry_dim, d_embed]
        src_emb = src_emb.reshape(batch_size, observation.shape[1], -1)  # [batch, num_entries, entry_dim * d_embed]
        src = self.dim_reduce(src_emb)  # [batch, num_entries, d_model]

        # Pass through encoder using inputs_embeds (already embedded)
        # Need to provide position_ids for sequences longer than 512
        num_entries = observation.shape[1]
        position_ids = torch.arange(num_entries, device=device)[None, :].expand(batch_size, -1)
        encoder_outputs = self.encoder(
            inputs_embeds=src,
            position_ids=position_ids
        ).last_hidden_state  # [batch, num_entries, d_model]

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
            formula_tokens: [batch_size, seq_len] token IDs
            encoder_outputs: [batch_size, num_entries, d_model] encoder hidden states

        Returns:
            policy_logits: [batch_size, vocab_size]
            value: [batch_size, 1]
        """
        batch_size, seq_len = formula_tokens.shape

        # Embed with positional encoding (following parent's forward() logic)
        tgt_emb = self.tgt_input_emb(formula_tokens)  # [batch, seq_len, d_model]
        pos_ids = torch.arange(seq_len, device=formula_tokens.device)[None, :]
        tgt = tgt_emb + self.tgt_position_emb(pos_ids)  # [batch, seq_len, d_model]
        tgt = tgt.float()

        # Use HF decoder with inputs_embeds and encoder_hidden_states
        # GPT2 returns hidden_states, not last_hidden_state
        decoder_output = self.decoder(
            inputs_embeds=tgt,
            encoder_hidden_states=encoder_outputs,
            use_cache=False,
            output_hidden_states=True
        )
        # GPT2: use .hidden_states[-1] for last layer output
        last_layer_output = decoder_output.hidden_states[-1] if hasattr(decoder_output, 'hidden_states') and decoder_output.hidden_states else decoder_output.logits

        # If we got logits, we need the hidden states before the lm_head
        # For GPT2: hidden_states is a tuple of all layers, we want the last one
        if hasattr(decoder_output, 'hidden_states') and decoder_output.hidden_states:
            hidden = decoder_output.hidden_states[-1]  # [batch, seq_len, d_model]
        else:
            # Fallback: if no hidden states, this won't work properly
            # This shouldn't happen with output_hidden_states=True
            raise ValueError("Decoder did not return hidden_states")

        # Get last hidden state
        last_hidden = hidden[:, -1, :]  # [batch, d_model]

        # Compute policy and value
        policy_logits = self.output_layer(last_hidden)  # [batch, vocab_size]
        value = self.value_head(last_hidden)  # [batch, 1]

        return policy_logits, value
