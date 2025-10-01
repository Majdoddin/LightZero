from easydict import EasyDict

# ==============================================================
# Quick Test Configuration for Boolformer MuZero
# ==============================================================
# Minimal settings to verify the integration works

collector_env_num = 2 #4   # Just 4 environments for quick test
n_episode = 2 #4           # 4 episodes
evaluator_env_num = 1
num_simulations = 5     # Minimal MCTS simulations
update_per_collect = 1
batch_size = 4#16
max_env_step = 5#100      # Stop after 100 steps

boolformer_muzero_config = dict(
    exp_name='data_boolformer/test_integration',
    env=dict(
        env_id='BoolformerMuZero-v0',
        mode='formula_generation',
        max_formula_length=20,  # Shorter for testing
        num_variables=4,        # Smaller: 2^4 = 16 entries
        vocab_size=32,
        truth_table_size=16,
        continuous=False,
        collector_env_num=collector_env_num,
        evaluator_env_num=evaluator_env_num,
        n_evaluator_episode=evaluator_env_num,
        manager=dict(shared_memory=False),
    ),
    policy=dict(
        model=dict(
            model_type='BoolformerMuZeroModel',  # Use our custom model
            observation_shape=(16, 5),  # 16 entries × 5 values (4 vars + 1 output)
            action_space_size=32,

            # Boolformer-specific (small for testing)
            input_vocab_size=2,
            output_vocab_size=32,
            d_model=128,
            d_embed=16,
            num_encoder_layers=1,
            num_decoder_layers=1,
            num_heads=4,
            dim_feedforward=256,
            dropout=0.1,
            max_formula_length=20,
            input_point_dim_max=5,
            max_truth_table_size=32,

            # AlphaZero mode: scalar values instead of categorical distribution
            categorical_distribution=False,
            reward_support_range=(0, 1, 1),  # Single bin for scalar reward
            value_support_range=(0, 1, 1),   # Single bin for scalar value
        ),
        model_path=None,
        cuda=True,
        env_type='not_board_games',
        game_segment_length=20,

        # Training settings
        update_per_collect=update_per_collect,
        batch_size=batch_size,
        optim_type='Adam',
        learning_rate=0.001,
        weight_decay=0.0,  # No weight decay (like original Boolformer)
        piecewise_decay_lr_scheduler=False,
        grad_clip_value=10.0,

        # MuZero-specific
        num_unroll_steps=1,
        td_steps=5,
        discount_factor=0.99,

        # MCTS settings
        num_simulations=num_simulations,
        mcts_ctree=False,  # Use Python MCTS for easier debugging
        reanalyze_ratio=0,
        n_episode=n_episode,
        eval_freq=int(50),

        # Replay buffer
        replay_buffer_size=1000,

        collector_env_num=collector_env_num,
        evaluator_env_num=evaluator_env_num,

        # Single-player MCTS
        value_delta_max=0.01,
        root_dirichlet_alpha=0.3,
        root_noise_weight=0.25,
    ),
)

boolformer_muzero_config = EasyDict(boolformer_muzero_config)
main_config = boolformer_muzero_config

boolformer_muzero_create_config = dict(
    env=dict(
        type='boolformer_muzero',
        import_names=['zoo.boolformer.envs.boolformer_muzero_env'],
    ),
    env_manager=dict(type='subprocess'),
    policy=dict(
        type='muzero',
        import_names=['lzero.policy.muzero'],
    ),
    collector=dict(
        type='episode_muzero',
        import_names=['lzero.worker.muzero_collector'],
    ),
    evaluator=dict(
        type='muzero',
        import_names=['lzero.worker.muzero_evaluator'],
    ),
)

boolformer_muzero_create_config = EasyDict(boolformer_muzero_create_config)
create_config = boolformer_muzero_create_config

if __name__ == "__main__":
    from lzero.entry import train_muzero
    import torch
    from zoo.boolformer.model.boolformer_muzero_model import BoolformerMuZeroModel
    from src.formula import Vocabulary
    from src.ConfigClasses import ConfigTransformer

    if main_config.policy.cuda and torch.cuda.is_available():
        main_config.policy.device = 'cuda'
    else:
        main_config.policy.device = 'cpu'

    print("Boolformer MuZero Quick Test:")
    print(f"Environment: {main_config.env.env_id}")
    print(f"Collector envs: {main_config.policy.collector_env_num}")
    print(f"Episodes per collect: {main_config.policy.n_episode}")
    print(f"MCTS simulations: {main_config.policy.num_simulations}")
    print(f"Max steps: {max_env_step}")
    print(f"Device: {main_config.policy.device}")
    print("\nThis should take 5-10 minutes to verify the integration works.\n")

    # Create vocabularies
    input_vocab = Vocabulary()
    input_vocab.id_to_token = {i: str(i) for i in range(2)}
    input_vocab.token_to_id = {str(i): i for i in range(2)}

    output_vocab = Vocabulary()
    output_vocab.id_to_token = {i: f"token_{i}" for i in range(32)}
    output_vocab.token_to_id = {f"token_{i}": i for i in range(32)}
    output_vocab.token_to_id["<SOS>"] = 0
    output_vocab.token_to_id["<EOS>"] = 1

    # Create model config
    model_cfg = EasyDict(main_config.policy.model)
    config = ConfigTransformer(hparams={
        'D_MODEL': model_cfg.d_model,
        'D_EMBED': model_cfg.d_embed,
        'NUM_ENCODER_LAYERS': model_cfg.num_encoder_layers,
        'NUM_DECODER_LAYERS': model_cfg.num_decoder_layers,
        'NUM_HEADS': model_cfg.num_heads,
        'DIM_FEEDFORWARD': model_cfg.dim_feedforward,
        'DROPOUT': model_cfg.dropout,
        'ATTENTION_SIZE': model_cfg.max_formula_length,
        'INPUT_POINT_DIM_MAX': model_cfg.input_point_dim_max,
        'NB_INPUT_TOKENS': model_cfg.input_vocab_size,
        'NB_OUTPUT_TOKENS': model_cfg.output_vocab_size,
        # Learning rate parameters (not used during inference but required by config)
        'LEARNING_RATE': 0.001,
        'WARMUP_STEPS': 1000,
        'STATIONARY_STEPS': 5000,
        'DECAY_STEPS': 10000,
        'WARMUP_START_FACTOR': 0.1,
        'DECAY_END_FACTOR': 0.1,
    })

    # Create model
    model = BoolformerMuZeroModel(
        config=config,
        input_vocab=input_vocab,
        output_vocab=output_vocab,
        max_truth_table_size=model_cfg.max_truth_table_size
    )

    # Keep model config for policy (it needs categorical_distribution, support_range, etc.)
    # Only remove model_type since we're passing the model instance directly
    main_config.policy.model.pop('model_type', None)

    train_muzero(
        [main_config, create_config],
        seed=0,
        model=model,
        model_path=main_config.policy.model_path,
        max_env_step=max_env_step
    )
