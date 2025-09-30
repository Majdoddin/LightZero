from easydict import EasyDict

# ==============================================================
# MuZero Configuration for Boolformer Formula Generation
# ==============================================================
# Key: MuZero provides batched MCTS inference for efficient GPU utilization
# We minimize dynamics model usage (num_unroll_steps=1) to rely on real environment

collector_env_num = 64  # Many environments for diverse truth tables
n_episode = 64          # Collect 64 complete episodes before training
evaluator_env_num = 3
num_simulations = 50    # MCTS simulations per action
update_per_collect = 6  # Training updates per collection
batch_size = 256        # Training batch size
max_env_step = int(1e6)
reanalyze_ratio = 0
num_unroll_steps = 1    # Minimal unroll (rely on real environment)

boolformer_muzero_config = dict(
    exp_name=f'data_boolformer/muzero_ns{num_simulations}_upc{update_per_collect}_seed0',
    env=dict(
        env_id='BoolformerMuZero-v0',
        mode='formula_generation',
        max_formula_length=50,
        num_variables=10,
        vocab_size=32,
        truth_table_size=1024,
        continuous=False,
        collector_env_num=collector_env_num,
        evaluator_env_num=evaluator_env_num,
        n_evaluator_episode=evaluator_env_num,
        manager=dict(shared_memory=False),
    ),
    policy=dict(
        model=dict(
            # observation_shape will be set by model
            observation_shape=(1024, 11),  # Truth table: 1024 entries × 11 values
            action_space_size=32,          # Vocab size

            # Boolformer-specific settings
            input_vocab_size=2,            # Binary {0, 1}
            output_vocab_size=32,          # Formula tokens
            d_model=512,
            d_embed=32,
            num_encoder_layers=6,
            num_decoder_layers=6,
            num_heads=8,
            dim_feedforward=2048,
            dropout=0.1,
            max_formula_length=50,
            input_point_dim_max=11,

            # MuZero value/reward support
            reward_support_range=(-1, 2, 1),  # {-1, 0, 1}
            value_support_range=(-1, 2, 1),   # {-1, 0, 1}
            categorical_distribution=True,
        ),
        model_path=None,
        cuda=True,
        env_type='not_board_games',  # Single-player mode
        game_segment_length=50,      # Max formula length

        # Training settings
        update_per_collect=update_per_collect,
        batch_size=batch_size,
        optim_type='AdamW',
        learning_rate=0.0003,
        piecewise_decay_lr_scheduler=False,
        grad_clip_value=10.0,

        # MuZero-specific
        num_unroll_steps=num_unroll_steps,
        td_steps=5,
        discount_factor=0.99,

        # MCTS settings
        num_simulations=num_simulations,
        mcts_ctree=True,  # Use C++ MCTS with batched inference
        reanalyze_ratio=reanalyze_ratio,
        n_episode=n_episode,
        eval_freq=int(1000),

        # Replay buffer: store ~20 collection cycles
        replay_buffer_size=20 * collector_env_num * 50,  # 20 × 64 × 50 = 64,000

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

# MuZero algorithm specification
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

    if main_config.policy.cuda and torch.cuda.is_available():
        main_config.policy.device = 'cuda'
    else:
        main_config.policy.device = 'cpu'

    print("Boolformer MuZero Config:")
    print(f"Environment: {main_config.env.env_id}")
    print(f"Collector envs: {main_config.policy.collector_env_num}")
    print(f"Episodes per collect: {main_config.policy.n_episode}")
    print(f"MCTS simulations: {main_config.policy.num_simulations}")
    print(f"Batched MCTS (ctree): {main_config.policy.mcts_ctree}")
    print(f"Device: {main_config.policy.device}")

    train_muzero(
        [main_config, create_config],
        seed=0,
        model_path=main_config.policy.model_path,
        max_env_step=max_env_step
    )
