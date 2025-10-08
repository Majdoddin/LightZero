"""
Boolformer environment for Gumbel AlphaZero.

This environment provides a true simulator interface for formula generation,
allowing MCTS to directly simulate formula construction without learned dynamics.
"""

import numpy as np
import gym
from typing import List, Dict, Any
from ding.envs import BaseEnv, BaseEnvTimestep
from ding.utils import ENV_REGISTRY


@ENV_REGISTRY.register('boolformer_alphazero')
class BoolformerAlphaZeroEnv(BaseEnv):
    """
    Boolformer environment using true simulator for AlphaZero-style MCTS.

    Unlike MuZero which uses learned dynamics, this environment provides
    a perfect simulator that can be copied and stepped during MCTS search.
    """

    def __init__(self, cfg: dict):
        self._cfg = cfg
        self.num_variables = cfg.get('num_variables', 10)
        self.max_formula_length = cfg.get('max_formula_length', 20)
        self.vocab_size = cfg.get('vocab_size', 8)  # Operators: AND, OR, NOT, XOR, NAND, NOR, XNOR, IMP

        # Action space: SOS + EOS + PAD + vocab tokens
        # But only EOS and vocab tokens can be generated
        self.action_space_size = self.vocab_size + 3  # +3 for SOS, EOS, PAD
        self._action_space = gym.spaces.Discrete(self.action_space_size)

        # Observation space: current formula tokens
        self._observation_space = gym.spaces.Box(
            low=0, high=self.action_space_size,
            shape=(self.max_formula_length,), dtype=np.int32
        )

        # Token IDs
        self.SOS_TOKEN = 0
        self.EOS_TOKEN = 1
        self.PAD_TOKEN = 2
        self.VOCAB_START = 3

        # State
        self._truth_table = None
        self._current_formula = []
        self._done = False

    def reset(self, start_player_index: int = 0, init_state: bytes = None,
              katago_policy_init: bool = False, katago_game_state=None):
        """
        Reset environment. Compatible with AlphaZero C++ interface.

        Args:
            start_player_index: Unused (single player)
            init_state: Serialized initial state (optional)
            katago_policy_init: Unused (KataGo specific)
            katago_game_state: Unused (KataGo specific)
        """
        # Generate new random truth table
        self._truth_table = self._generate_truth_table()

        # Reset formula to just SOS token
        self._current_formula = [self.SOS_TOKEN]
        self._done = False

        return self._get_observation()

    def step(self, action: int):
        """
        Take one step: append token to formula.

        Args:
            action: Token ID to append

        Returns:
            obs, reward, done, info
        """
        if self._done:
            raise RuntimeError("Episode is done, call reset()")

        # Append token to formula
        self._current_formula.append(action)

        # Check if episode is done
        if action == self.EOS_TOKEN or len(self._current_formula) >= self.max_formula_length:
            self._done = True
            reward = self._compute_reward()
        else:
            reward = 0.0

        obs = self._get_observation()
        info = {}

        return obs, reward, self._done, info

    def _generate_truth_table(self) -> np.ndarray:
        """
        Generate random truth table.

        Returns:
            truth_table: [num_entries, num_variables+1] array
                        Each row: [x1, x2, ..., xN, output]
        """
        num_entries = 2 ** self.num_variables
        truth_table = np.zeros((num_entries, self.num_variables + 1), dtype=np.int32)

        # Fill input variables
        for i in range(num_entries):
            for j in range(self.num_variables):
                truth_table[i, j] = (i >> j) & 1

        # Generate random output function
        truth_table[:, -1] = np.random.randint(0, 2, size=num_entries)

        return truth_table

    def _compute_reward(self) -> float:
        """
        Compute reward for completed formula.

        TODO: Implement actual formula evaluation against truth table.
        For now, return 0.0 (need symbolic logic evaluator).
        """
        # Placeholder: would need to parse formula and evaluate
        return 0.0

    def _get_observation(self) -> np.ndarray:
        """
        Get current observation (formula tokens padded to max length).

        Returns:
            obs: [max_formula_length] array of token IDs
        """
        obs = np.full(self.max_formula_length, self.PAD_TOKEN, dtype=np.int32)
        formula_len = min(len(self._current_formula), self.max_formula_length)
        obs[:formula_len] = self._current_formula[:formula_len]
        return obs

    @property
    def legal_actions(self) -> List[int]:
        """
        Get list of legal actions (required by AlphaZero C++ interface).

        Returns:
            List of legal action IDs
        """
        if self._done:
            return []

        # Can always generate EOS or any vocab token
        # Cannot generate SOS (0) or PAD (2)
        legal = [self.EOS_TOKEN]  # EOS (1)
        legal.extend(range(self.VOCAB_START, self.action_space_size))  # Vocab tokens (3-10)

        return legal

    def clone(self):
        """
        Create a deep copy of the environment for MCTS simulation.

        Returns:
            Cloned environment
        """
        import copy
        return copy.deepcopy(self)

    def __repr__(self):
        return f"BoolformerAlphaZeroEnv(formula={self._current_formula}, done={self._done})"

    @property
    def observation_space(self):
        return self._observation_space

    @property
    def action_space(self):
        return self._action_space

    @property
    def reward_space(self):
        return gym.spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

    def close(self):
        pass

    def seed(self, seed: int):
        np.random.seed(seed)

    def __del__(self):
        self.close()
