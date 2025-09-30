"""
Test script for Boolformer MuZero integration.
"""

import sys
import torch
import numpy as np

# Test environment
def test_environment():
    print("=" * 60)
    print("Testing Boolformer Environment")
    print("=" * 60)

    from zoo.boolformer.envs.boolformer_muzero_env import BoolformerMuZeroEnv
    from easydict import EasyDict

    cfg = EasyDict({
        'env_id': 'BoolformerMuZero-v0',
        'mode': 'formula_generation',
        'max_formula_length': 50,
        'num_variables': 10,
        'vocab_size': 32,
        'truth_table_size': 1024,
    })

    env = BoolformerMuZeroEnv(cfg)

    # Test reset
    print("\n1. Testing reset()...")
    obs = env.reset()
    print(f"   Observation shape: {obs['observation'].shape}")
    print(f"   Action mask shape: {obs['action_mask'].shape}")
    print(f"   Expected: (1024, 11) and (32,)")
    assert obs['observation'].shape == (1024, 11), "Observation shape mismatch"
    assert obs['action_mask'].shape == (32,), "Action mask shape mismatch"
    print("   ✓ Reset passed")

    # Test step
    print("\n2. Testing step()...")
    action = 5  # Arbitrary token
    timestep = env.step(action)
    print(f"   Reward: {timestep.reward}")
    print(f"   Done: {timestep.done}")
    print(f"   Formula length: {len(timestep.info['formula'])}")
    assert len(timestep.info['formula']) == 1, "Formula should have 1 token"
    print("   ✓ Step passed")

    # Test multiple steps
    print("\n3. Testing multiple steps...")
    for i in range(5):
        action = np.random.randint(0, 32)
        timestep = env.step(action)
    print(f"   Formula length after 5 more steps: {len(timestep.info['formula'])}")
    assert len(timestep.info['formula']) == 6, "Formula should have 6 tokens"
    print("   ✓ Multiple steps passed")

    print("\n✓ Environment tests passed!")


# Test model
def test_model():
    print("\n" + "=" * 60)
    print("Testing Boolformer Model")
    print("=" * 60)

    from zoo.boolformer.model.boolformer_muzero_model import BoolformerMuZeroModel
    from src.ConfigClasses import ConfigTransformer
    from src.formula import Vocabulary

    # Create vocabularies
    print("\n1. Creating vocabularies...")
    input_vocab = Vocabulary()
    input_vocab.id_to_token = {i: str(i) for i in range(2)}
    input_vocab.token_to_id = {str(i): i for i in range(2)}

    output_vocab = Vocabulary()
    output_vocab.id_to_token = {i: f"token_{i}" for i in range(32)}
    output_vocab.token_to_id = {f"token_{i}": i for i in range(32)}
    output_vocab.token_to_id["<SOS>"] = 0
    output_vocab.token_to_id["<EOS>"] = 1
    print("   ✓ Vocabularies created")

    # Create config dict instead of ConfigTransformer instance
    print("\n2. Creating model config...")
    from easydict import EasyDict
    config = EasyDict({
        'D_MODEL': 512,
        'D_EMBED': 32,
        'NUM_ENCODER_LAYERS': 2,  # Smaller for testing
        'NUM_DECODER_LAYERS': 2,
        'NUM_HEADS': 8,
        'DIM_FEEDFORWARD': 1024,
        'DROPOUT': 0.1,
        'ATTENTION_SIZE': 50,  # max_formula_length
        'INPUT_POINT_DIM_MAX': 11,
        'NB_INPUT_TOKENS': 2,
        'NB_OUTPUT_TOKENS': 32
    })
    print("   ✓ Config created")

    # Create model
    print("\n3. Creating model...")
    model = BoolformerMuZeroModel(config, input_vocab, output_vocab)
    model.eval()
    print("   ✓ Model created")

    # Test initial_inference
    print("\n4. Testing initial_inference()...")
    batch_size = 4
    observation = torch.randint(0, 2, (batch_size, 1024, 11))

    with torch.no_grad():
        output = model.initial_inference(observation)

    print(f"   Value shape: {output.value.shape}")
    print(f"   Policy logits shape: {output.policy_logits.shape}")
    print(f"   Latent state shape: {output.latent_state.shape}")
    print(f"   Encoder outputs shape: {output.encoder_outputs.shape}")

    vocab_size = len(output_vocab)
    assert output.value.shape == (batch_size,), f"Value shape mismatch: {output.value.shape}"
    assert output.policy_logits.shape == (batch_size, vocab_size), f"Policy shape mismatch: {output.policy_logits.shape} vs expected ({batch_size}, {vocab_size})"
    assert output.latent_state.shape == (batch_size, 1), f"Latent state shape mismatch: {output.latent_state.shape}"
    assert output.encoder_outputs.shape == (batch_size, 1024, 512), f"Encoder outputs shape mismatch: {output.encoder_outputs.shape}"
    print("   ✓ Initial inference passed")

    # Test recurrent_inference
    print("\n5. Testing recurrent_inference()...")
    action = torch.randint(0, 32, (batch_size,))

    with torch.no_grad():
        output2 = model.recurrent_inference(
            output.latent_state,
            output.encoder_outputs,
            action
        )

    print(f"   New latent state shape: {output2.latent_state.shape}")
    assert output2.latent_state.shape == (batch_size, 2), "Latent state should grow"
    print("   ✓ Recurrent inference passed")

    print("\n✓ Model tests passed!")


if __name__ == "__main__":
    try:
        test_environment()
        test_model()
        print("\n" + "=" * 60)
        print("ALL TESTS PASSED! ✓")
        print("=" * 60)
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
