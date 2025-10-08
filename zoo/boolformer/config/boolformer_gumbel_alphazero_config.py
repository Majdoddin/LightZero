"""
Boolformer Gumbel AlphaZero Configuration.

Uses true environment simulator (no learned dynamics model).
"""

from easydict import EasyDict

# ==============================================================
# User-configurable parameters
# ==============================================================
num_variables = 3#10
max_formula_length = 20
vocab_size = 8  # AND, OR, NOT, XOR, NAND, NOR, XNOR, IMP
action_space_size = vocab_size + 3  # +3 for SOS, EOS, PAD

collector_env_num = 2 # 8
evaluator_env_num = 2 #3
n_episode = 2 # 8
num_simulations = 3 #50
update_per_collect = 2 #100
batch_size = 2 #256
max_env_step = int(1e5)
mcts_ctree = True

# ==============================================================
# Main configuration
# ==============================================================
boolformer_gumbel_alphazero_config = dict(
    exp_name=f'data_boolformer_gaz/gumbel_alphazero_ns{num_simulations}_upc{update_per_collect}_seed0',
    env=dict(
        stop_value=1.0,  # Stop when reward reaches 1.0 (perfect match)
        num_variables=num_variables,
        max_formula_length=max_formula_length,
        vocab_size=vocab_size,
        collector_env_num=collector_env_num,
        evaluator_env_num=evaluator_env_num,
        n_evaluator_episode=evaluator_env_num,
        manager=dict(shared_memory=False),

        # AlphaZero simulation environment config
        env_type='not_board_games',  # Single-player
        battle_mode='play_with_bot_mode',  # Single player acts as "bot mode"
        alphazero_mcts_ctree=mcts_ctree,
    ),
    policy=dict(
        mcts_ctree=mcts_ctree,
        env_type='not_board_games',
        action_type='fixed_action_space',

        # Simulation environment configuration
        simulation_env_id='boolformer_alphazero',
        simulation_env_config_type='default',
        alphazero_mcts_ctree=mcts_ctree,

        model=dict(
            observation_shape=(max_formula_length,),
            action_space_size=action_space_size,
            num_variables=num_variables,
            max_formula_length=max_formula_length,
            d_model=128,
            encoder_layers=1,
            encoder_heads=4,
            value_support_size=1,  # Scalar value
        ),

        cuda=True,
        update_per_collect=update_per_collect,
        batch_size=batch_size,
        optim_type='Adam',
        learning_rate=0.001,
        grad_clip_value=10.0,
        value_weight=1.0,
        entropy_weight=0.0,

        # Gumbel-specific
        mcts=dict(
            num_simulations=num_simulations,
            max_num_considered_actions=2,  # Sequential halving parameter
        ),

        n_episode=n_episode,
        eval_freq=int(1000),
        collector_env_num=collector_env_num,
        evaluator_env_num=evaluator_env_num,
    ),
)

boolformer_gumbel_alphazero_config = EasyDict(boolformer_gumbel_alphazero_config)
main_config = boolformer_gumbel_alphazero_config

boolformer_gumbel_alphazero_create_config = dict(
    env=dict(
        type='boolformer_alphazero',
        import_names=['zoo.boolformer.envs.boolformer_alphazero_env'],
    ),
    env_manager=dict(type='subprocess'),
    policy=dict(
        type='gumbel_alphazero',
        import_names=['lzero.policy.gumbel_alphazero'],
    ),
    collector=dict(
        type='episode_alphazero',
        get_train_sample=False,
        import_names=['lzero.worker.alphazero_collector'],
    ),
    evaluator=dict(
        type='alphazero',
        import_names=['lzero.worker.alphazero_evaluator'],
    ),
)

boolformer_gumbel_alphazero_create_config = EasyDict(boolformer_gumbel_alphazero_create_config)
create_config = boolformer_gumbel_alphazero_create_config

if __name__ == '__main__':
    from lzero.entry import train_alphazero
    from zoo.boolformer.model.boolformer_alphazero_model import BoolformerAlphaZeroModel
    import torch

    # Create custom model
    model = BoolformerAlphaZeroModel(
        observation_shape=(max_formula_length,),
        action_space_size=action_space_size,
        num_variables=num_variables,
        max_formula_length=max_formula_length,
        d_model=128,
        encoder_layers=1,
        encoder_heads=4,
        value_support_size=1,
    )

    if main_config.policy.cuda and torch.cuda.is_available():
        model = model.cuda()

    train_alphazero([main_config, create_config], seed=0, model=model, max_env_step=max_env_step)
