from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from generative_ts.exp.run_related_baseline_smoke import RUNNERS


def test_related_baseline_smoke_runners_finish():
    for i, (name, runner) in enumerate(RUNNERS.items()):
        result = runner(100 + i, 3)
        assert result.algorithm
        assert result.horizon == 3
        assert result.cumulative_regret == result.cumulative_regret
        assert result.cumulative_reward == result.cumulative_reward
