"""
Quick test script for Boolformer Gumbel AlphaZero integration.
"""

import torch
import numpy as np
from zoo.boolformer.envs.boolformer_alphazero_env import BoolformerAlphaZeroEnv
from zoo.boolformer.model.boolformer_alphazero_model import BoolformerAlphaZeroModel

def test_environment():
    """Test environment basic functionality."""
    print("=" * 60)
    print("Testing Boolformer AlphaZero Environment")
    print("=" * 60)

    cfg = {
        'num_variables': 10,
        'max_formula_length': 20,
        'vocab_size': 8,
    }

    env = BoolformerAlphaZeroEnv(cfg)

    # Test reset
    obs = env.reset()
    print(f"✓ Reset works: obs shape = {obs.shape}")
    print(f"  Initial formula: {obs[:5]}...")  # Show first 5 tokens

    # Test legal actions
    legal = env.legal_actions
    print(f"✓ Legal actions: {len(legal)} actions available")
    print(f"  Legal actions: {legal}")

    # Test step
    action = legal[0]  # Take first legal action (probably EOS=1)
    obs, reward, done, info = env.step(action)
    print(f"✓ Step works: action={action}, reward={reward}, done={done}")

    # Test clone
    env2 = env.clone()
    print(f"✓ Clone works: cloned env = {env2}")

    print("\nEnvironment tests passed! ✓\n")


def test_model():
    """Test model basic functionality."""
    print("=" * 60)
    print("Testing Boolformer AlphaZero Model")
    print("=" * 60)

    model = BoolformerAlphaZeroModel(
        observation_shape=(20,),
        action_space_size=11,
        num_variables=10,
        max_formula_length=20,
        d_model=128,
    )

    print(f"✓ Model created: {model.__class__.__name__}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test forward pass
    batch_size = 4
    obs = torch.randint(0, 11, (batch_size, 20))

    policy_logits, value = model(obs)
    print(f"✓ Forward pass works:")
    print(f"  Input shape: {obs.shape}")
    print(f"  Policy logits shape: {policy_logits.shape}")
    print(f"  Value shape: {value.shape}")

    # Test compute_policy_value
    policy_probs, value = model.compute_policy_value(obs)
    print(f"✓ compute_policy_value works:")
    print(f"  Policy probs shape: {policy_probs.shape}")
    print(f"  Policy probs sum: {policy_probs.sum(dim=-1)}")  # Should be ~1.0

    print("\nModel tests passed! ✓\n")


def test_integration():
    """Test environment + model integration."""
    print("=" * 60)
    print("Testing Environment + Model Integration")
    print("=" * 60)

    # Create environment
    cfg = {
        'num_variables': 10,
        'max_formula_length': 20,
        'vocab_size': 8,
    }
    env = BoolformerAlphaZeroEnv(cfg)

    # Create model
    model = BoolformerAlphaZeroModel(
        observation_shape=(20,),
        action_space_size=11,
    )
    model.eval()

    # Run a few steps
    obs = env.reset()

    for step in range(3):
        # Get policy from model
        obs_tensor = torch.from_numpy(obs).unsqueeze(0).long()
        with torch.no_grad():
            policy_probs, value = model.compute_policy_value(obs_tensor)

        # Sample action from legal actions
        legal = env.legal_actions
        if not legal:
            break

        # Simple policy: uniform over legal actions
        action = np.random.choice(legal)

        print(f"Step {step}: action={action}, value={value.item():.3f}")

        # Take step
        obs, reward, done, info = env.step(action)

        if done:
            print(f"Episode done! Final reward: {reward}")
            break

    print("\nIntegration test passed! ✓\n")


if __name__ == '__main__':
    test_environment()
    test_model()
    test_integration()

    print("=" * 60)
    print("All tests passed! ✓✓✓")
    print("=" * 60)
