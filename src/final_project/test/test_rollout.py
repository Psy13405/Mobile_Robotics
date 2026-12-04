import pytest

# Pose helper to create float tuple
def pose(x: float, y: float, theta: float):
    return (x, y, theta)

## Unit test!
def test_straight_rollout_toward_goal_all_aggregations():
    """
    Worked example.

        Goal   : (0.0, 5.0)          # straight ahead along +y
        Start  : (0, 0, theta=0)     # theta=0 faces +y in this codebase
        Rollout: straight line up +y, every pose aimed at the goal.

    Per-pose heading is 1.0 at every step, so:
        LAST -> 1.0
        MEAN -> 1.0
        SUM  -> 5.0   (five poses)
    with alpha = 1.0.
    """
    goal = (0.0, 5.0)
    rollout = [
        pose(0.0, 0.0, 0.0),
        pose(0.0, 1.0, 0.0),
        pose(0.0, 2.0, 0.0),
        pose(0.0, 3.0, 0.0),
        pose(0.0, 4.0, 0.0),
    ]

    # If this fails, the bug is in `heading_at`
    for s in rollout:
        h = HeadingCritic().heading_at(s, goal)
        assert h == pytest.approx(1.0, abs=1e-9), (
            f"Expected heading=1.0 at pose {s}, got {h}. "
            "Check that facing direction is (sin(theta), cos(theta))."
        )

    # Check each aggregation mode end-to-end
    expected = { Aggregation.LAST: 1.0, Aggregation.MEAN: 1.0, Aggregation.SUM:  5.0,}
    for agg, want in expected.items():
        critic = HeadingCritic(alpha=1.0, aggregation=agg)
        got = critic.score(rollout, goal)

        # Print all methods and their scores to compare
        print(f"Aggregation method: {agg.value}; Score: {got:.1f}")

        assert got == pytest.approx(want, abs=1e-9), (
            f"aggregation={agg.value}: expected {want}, got {got}. "
            "Check HeadingCritic._aggregate and the alpha scaling in score()."
        )


test_straight_rollout_toward_goal_all_aggregations()