"""
Boolformer MuZero Environment

Environment for formula generation from truth tables.
Each episode generates one formula for one truth table.
"""

import copy
import numpy as np
import torch
import gym
from typing import Optional
from ding.envs import BaseEnv, BaseEnvTimestep
from ding.utils import ENV_REGISTRY
from easydict import EasyDict

# Import Boolformer components
import sys
import os
boolformer_path = os.path.join(os.path.dirname(__file__), '../../../../..')
sys.path.insert(0, boolformer_path)

from src.formula import Formula, Vocabulary
from src.ConfigClasses import ConfigFormula


@ENV_REGISTRY.register('boolformer_muzero')
class BoolformerMuZeroEnv(BaseEnv):
    """
    Environment for Boolformer formula generation with MuZero.

    Each episode:
    1. Generate a random truth table (or load one)
    2. Agent generates formula tokens one by one
    3. Episode ends when EOS token is generated or max length reached
    4. Reward = +1 if formula matches truth table, -1 otherwise
    """

    config = dict(
        env_id='BoolformerMuZero-v0',
        mode='formula_generation',
        max_formula_length=50,
        num_variables=10,
        vocab_size=32,
        truth_table_size=1024,  # 2^10
        collector_env_num=64,
        evaluator_env_num=3,
        n_evaluator_episode=3,
        manager=dict(shared_memory=False),
    )

    @classmethod
    def default_config(cls) -> EasyDict:
        cfg = EasyDict(copy.deepcopy(cls.config))
        cfg.cfg_type = cls.__name__ + 'Dict'
        return cfg

    def __init__(self, cfg: EasyDict) -> None:
        """
        Initialize Boolformer environment.

        Args:
            cfg: Configuration dictionary
        """
        self.cfg = cfg
        self._init_flag = False
        self._seed = None
        self._dynamic_seed = True

        # Environment settings
        self.max_formula_length = cfg.max_formula_length
        self.num_variables = cfg.num_variables
        self.vocab_size = cfg.vocab_size
        self.truth_table_size = cfg.truth_table_size

        # Create vocabularies
        # TODO: Load actual Boolformer vocabularies
        self.output_vocab = self._create_output_vocab()

        # Current episode state
        self.truth_table = None
        self.current_formula = []  # List of token IDs
        self.target_formula = None  # For supervised mode (optional)

        # Observation and action spaces
        # Observation: truth table as (num_entries, entry_dim)
        self._observation_space = gym.spaces.Box(
            low=0, high=1,
            shape=(self.truth_table_size, 11),  # 11 = 10 vars + 1 output
            dtype=np.int32
        )
        self._action_space = gym.spaces.Discrete(self.vocab_size)
        self._reward_space = gym.spaces.Box(
            low=-1, high=1, shape=(1,), dtype=np.float32
        )

    def _create_output_vocab(self):
        """Create output vocabulary for formula tokens."""
        # Simplified vocabulary
        # TODO: Load actual Boolformer vocabulary
        vocab = Vocabulary()
        vocab.id_to_token = {i: f"token_{i}" for i in range(self.vocab_size)}
        vocab.token_to_id = {f"token_{i}": i for i in range(self.vocab_size)}
        vocab.token_to_id["<SOS>"] = 0
        vocab.token_to_id["<EOS>"] = 1
        vocab.token_to_id["<PAD>"] = 2
        return vocab

    def reset(self) -> dict:
        """
        Reset environment for new episode.

        Returns:
            observation: Dictionary with truth table and action mask
        """
        if not self._init_flag:
            self._init_flag = True

        # Generate random truth table
        self.truth_table = self._generate_truth_table()
        self.current_formula = []

        # Return observation
        obs = {
            'observation': self.truth_table,
            'action_mask': self._get_action_mask(),
            'to_play': -1,  # Single player
        }
        return obs

    def _generate_truth_table(self) -> np.ndarray:
        """
        Generate random truth table.

        Returns:
            truth_table: [num_entries, 11] array
                        Each row: [x1, x2, ..., x10, output]
        """
        # Generate all 2^10 = 1024 possible input combinations
        num_entries = 2 ** self.num_variables
        truth_table = np.zeros((num_entries, self.num_variables + 1), dtype=np.int32)

        # Fill input variables
        for i in range(num_entries):
            for j in range(self.num_variables):
                truth_table[i, j] = (i >> j) & 1

        # Generate random output function
        # TODO: Use actual formula generation from Boolformer
        truth_table[:, -1] = np.random.randint(0, 2, size=num_entries)

        return truth_table

    def _get_action_mask(self) -> np.ndarray:
        """
        Get action mask (which tokens are valid).

        Returns:
            action_mask: [vocab_size] binary array
        """
        # For now, allow all tokens
        # TODO: Implement grammar-based masking
        action_mask = np.ones(self.vocab_size, dtype=np.int8)
        return action_mask

    def step(self, action: int) -> BaseEnvTimestep:
        """
        Take one step: append token to formula.

        Args:
            action: Token ID to append

        Returns:
            BaseEnvTimestep with observation, reward, done, info
        """
        # Append token to formula
        self.current_formula.append(action)

        # Check if episode is done
        eos_id = self.output_vocab.token_to_id.get("<EOS>", 1)
        done = (action == eos_id) or (len(self.current_formula) >= self.max_formula_length)

        # Compute reward
        if done:
            reward = self._compute_reward()
        else:
            reward = 0  # No intermediate rewards

        # Get next observation
        obs = {
            'observation': self.truth_table,
            'action_mask': self._get_action_mask(),
            'to_play': -1,
        }

        return BaseEnvTimestep(obs, reward, done, {'formula': self.current_formula})

    def _compute_reward(self) -> float:
        """
        Compute reward based on formula correctness.

        Returns:
            reward: +1 if correct, -1 if incorrect, 0 if invalid
        """
        # Dummy implementation: reward based on formula length
        # Prefer shorter formulas (encourage efficiency)
        if len(self.current_formula) == 0:
            return -1.0

        # Simple heuristic: penalize very short or very long formulas
        length = len(self.current_formula)
        if length < 3:
            return -1.0
        elif length > self.max_formula_length * 0.8:
            return -0.5
        else:
            # Random reward for now (will implement proper checking later)
            return float(np.random.choice([-1.0, 1.0]))

    def seed(self, seed: int, dynamic_seed: bool = True) -> None:
        """
        Set random seed.

        Args:
            seed: Random seed
            dynamic_seed: Whether to use dynamic seeding
        """
        self._seed = seed
        self._dynamic_seed = dynamic_seed
        np.random.seed(self._seed)

    def close(self) -> None:
        """Close environment."""
        if self._init_flag:
            self._init_flag = False

    @property
    def observation_space(self) -> gym.spaces.Space:
        return self._observation_space

    @property
    def action_space(self) -> gym.spaces.Space:
        return self._action_space

    @property
    def reward_space(self) -> gym.spaces.Space:
        return self._reward_space

    def __repr__(self) -> str:
        return f"BoolformerMuZeroEnv({self.cfg.env_id})"
