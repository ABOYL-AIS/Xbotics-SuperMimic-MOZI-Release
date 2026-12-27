"""Run the pinned upstream trainer with eager CUDA policy updates."""

from rl.tasks.supermimic.learners import policy_learner
from rl.tasks.supermimic.train import main


def eager_update(update, state):
    # Upstream's foot reward uses list indexing during BPTT. With this
    # pinned torch build it cannot run inside CUDA graph capture.
    return update


if __name__ == "__main__":
    policy_learner.CapturedUpdate = eager_update
    main()
