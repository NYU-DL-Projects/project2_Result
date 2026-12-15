"""T83. Test a one-operation stopping reward on matched unguided GRPO samples."""
from pathlib import Path
from mixed_panel_grpo import run_pair
from stop_after_work import control_reward, stop_reward

PLAN = dict(
    task="T83", parent_task="T82", feature="stop",
    parent="12-07-01-38_D_grpo-reward-sampling-T82-fromT81-literal-split",
    arm="t81-control", weight="68d790611a4f17f903799f3a25c34e7b2d89c5e234393a18153a566f465eb4a0",
    counts=(12, 12, 12, 12, 12, 60), panel_seed=8301, train_seed=211,
    rewards={"mixed-control": control_reward, "stop": stop_reward},
    protocol="Both arms preserve the T82 literal split reward on multiply–subtract. The treatment "
             "rewards copying the terminal result of a single requested equation to FINAL and "
             "downweights wrong finals after extra equations. Rollouts and greedy evaluation are unconstrained.",
)

if __name__ == "__main__":
    import sys
    run_pair(Path(sys.argv[1]), **PLAN)
