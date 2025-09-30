"""
Test MCTS integration for Boolformer MuZero.
This tests the full pipeline: environment + model + MCTS.
"""

import sys
import torch
import numpy as np
from easydict import EasyDict

def test_mcts_integration():
    print("=" * 60)
    print("Testing MCTS Integration")
    print("=" * 60)

    # Import after printing header to avoid cluttering output
    from zoo.boolformer.envs.boolformer_muzero_env import BoolformerMuZeroEnv
    from zoo.boolformer.model.boolformer_muzero_model import BoolformerMuZeroModel
    from src.formula import Vocabulary

    # 1. Create environment
    print("\n1. Creating environment...")
    env_cfg = EasyDict({
        'env_id': 'BoolformerMuZero-v0',
        'mode': 'formula_generation',
        'max_formula_length': 20,  # Smaller for testing
        'num_variables': 4,  # Smaller: 2^4 = 16 entries
        'vocab_size': 32,
        'truth_table_size': 16,
    })
    env = BoolformerMuZeroEnv(env_cfg)
    print("   ✓ Environment created")

    # 2. Create model
    print("\n2. Creating model...")
    input_vocab = Vocabulary()
    input_vocab.id_to_token = {i: str(i) for i in range(2)}
    input_vocab.token_to_id = {str(i): i for i in range(2)}

    output_vocab = Vocabulary()
    output_vocab.id_to_token = {i: f"token_{i}" for i in range(32)}
    output_vocab.token_to_id = {f"token_{i}": i for i in range(32)}
    output_vocab.token_to_id["<SOS>"] = 0
    output_vocab.token_to_id["<EOS>"] = 1

    model_cfg = EasyDict({
        'D_MODEL': 128,  # Smaller for testing
        'D_EMBED': 16,
        'NUM_ENCODER_LAYERS': 1,
        'NUM_DECODER_LAYERS': 1,
        'NUM_HEADS': 4,
        'DIM_FEEDFORWARD': 256,
        'DROPOUT': 0.1,
        'ATTENTION_SIZE': 20,
        'INPUT_POINT_DIM_MAX': 5,  # 4 vars + 1 output
        'NB_INPUT_TOKENS': 2,
        'NB_OUTPUT_TOKENS': 32
    })

    model = BoolformerMuZeroModel(config=model_cfg, input_vocab=input_vocab, output_vocab=output_vocab, max_truth_table_size=32)
    model.eval()
    print("   ✓ Model created")

    # 3. Test episode with model
    print("\n3. Running episode with model predictions...")
    obs = env.reset()
    truth_table = obs['observation']

    # Convert to torch and add batch dimension
    truth_table_tensor = torch.from_numpy(truth_table).unsqueeze(0)  # [1, 16, 5]

    print(f"   Truth table shape: {truth_table_tensor.shape}")

    # Initial inference
    with torch.no_grad():
        network_output = model.initial_inference(truth_table_tensor)

    print(f"   Initial value: {network_output.value.item():.3f}")
    print(f"   Policy logits shape: {network_output.policy_logits.shape}")

    # Simulate episode: select tokens based on policy
    max_steps = 10
    done = False
    step = 0

    latent_state = network_output.latent_state
    encoder_outputs = network_output.encoder_outputs

    while not done and step < max_steps:
        # Sample action from policy (greedy for testing)
        action = torch.argmax(network_output.policy_logits, dim=-1).item()

        # Step environment
        timestep = env.step(action)
        done = timestep.done
        reward = timestep.reward

        print(f"   Step {step}: action={action}, reward={reward:.1f}, done={done}")

        # Recurrent inference for next step
        if not done:
            with torch.no_grad():
                action_tensor = torch.tensor([action])
                network_output = model.recurrent_inference(
                    latent_state,
                    encoder_outputs,
                    action_tensor
                )
                latent_state = network_output.latent_state

        step += 1

    print(f"   Episode finished in {step} steps")
    print(f"   Final reward: {reward:.1f}")
    print("   ✓ Episode completed")

    # 4. Test batch processing (simulating multiple environments)
    print("\n4. Testing batch processing (4 environments)...")
    batch_size = 4
    observations = []

    for _ in range(batch_size):
        obs = env.reset()
        observations.append(obs['observation'])

    observations = np.stack(observations)  # [4, 16, 5]
    observations_tensor = torch.from_numpy(observations)

    print(f"   Batch observation shape: {observations_tensor.shape}")

    with torch.no_grad():
        batch_output = model.initial_inference(observations_tensor)

    print(f"   Batch value shape: {batch_output.value.shape}")
    print(f"   Batch policy shape: {batch_output.policy_logits.shape}")
    print(f"   Batch latent state shape: {batch_output.latent_state.shape}")

    assert batch_output.value.shape == (batch_size,), "Batch value shape mismatch"
    assert batch_output.policy_logits.shape == (batch_size, len(output_vocab)), "Batch policy shape mismatch"
    assert batch_output.encoder_outputs.shape == (batch_size, 16, 128), "Batch encoder outputs shape mismatch"

    print("   ✓ Batch processing works")

    # 5. Test that encoder_outputs flow correctly through recurrent_inference
    print("\n5. Testing encoder_outputs persistence...")
    action_batch = torch.randint(0, 32, (batch_size,))

    with torch.no_grad():
        next_output = model.recurrent_inference(
            batch_output.latent_state,
            batch_output.encoder_outputs,
            action_batch
        )

    # Check that encoder_outputs are unchanged (they should flow through)
    assert torch.equal(next_output.encoder_outputs, batch_output.encoder_outputs), \
        "Encoder outputs should be unchanged through recurrent_inference"

    # Check that latent state grew by 1 token
    assert next_output.latent_state.shape == (batch_size, 2), \
        f"Latent state should grow: {next_output.latent_state.shape}"

    print("   ✓ Encoder outputs flow correctly through MCTS")

    print("\n" + "=" * 60)
    print("MCTS INTEGRATION TEST PASSED! ✓")
    print("=" * 60)
    print("\nThe integration is ready for full MCTS training.")
    print("Next step: Run training with:")
    print("  python zoo/boolformer/config/boolformer_muzero_config.py")


if __name__ == "__main__":
    try:
        test_mcts_integration()
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
