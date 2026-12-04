from enum import Enum
import numpy as np

# Three aggregate strategies are supported:
#   Aggregation.LAST -> score *only the final pose*
#   Aggregation.MEAN -> mean heading score over *all* poses
#   Aggregation.SUM  -> sum of heading scores over *all* poses

class Aggregation(str, Enum):
    LAST = "last"
    MEAN = "mean"
    SUM  = "sum"


# Example Heading critic class
class HeadingCritic:
    """
    Scores a trajectory by how well the robot's heading points at the goal.

    Per pose i:
        goal_dir_i = normalize( (goal_x - x_i), (goal_y - y_i) )
        facing_i   = ( sin(theta_i), cos(theta_i) )     # see convention note
        heading_i  = dot(facing_i, goal_dir_i)          # in [-1, 1]

    Trajectory score:
        G = alpha * aggregate(heading_0 ... heading_T)
    """

    def __init__(
        self,
        alpha: float = 1.0,
        aggregation: Aggregation = Aggregation.MEAN,
    ):
        self.alpha = alpha
        self.aggregation = Aggregation(aggregation)

    # TODO 1: single-pose heading score. Determine the difference between the robot's
    # heading and the goal for each point in the path
    def heading_at(self, state, goal, eps=1e-6,):
        """
        Return the cosine similarity between the robot's facing direction
        and the direction from the robot to the goal. Value in [-1, 1].

        Hints:
            * if the robot is already at the goal (distance < eps), return 1.0
            * facing direction is (sin(theta), cos(theta))   <-- NOT (cos, sin)
            * use np.hypot to get the distance, then normalise the goal vector
            * clip the final dot product to [-1, 1] to guard against fp noise
        """
        # Store argument tuples in seperate variables
        x, y, theta = state
        goal_x, goal_y = goal

        # Find distance between current point and goal
        dx = goal_x - x
        dy = goal_y - y
        dist = np.hypot(dx, dy)

        if dist < eps:
          return 1.0

        # Normalize the goal vector and find dot product
        facing = (math.sin(theta), math.cos(theta))
        goal_dir = (dx / dist, dy / dist)
        dot_product = np.dot(facing, goal_dir)
        return float(np.clip(dot_product, -1, 1))

    # Aggregation over the trajectory. This is where we turn the whole path into a single score
    def _aggregate(self, headings):
        """
        Collapse per-pose headings into a single number according to
        `self.aggregation`.

        Requirements:
            Aggregation.LAST -> headings[-1]
            Aggregation.MEAN -> np.mean(headings)
            Aggregation.SUM  -> np.sum(headings)
            anything else    -> raise ValueError
        """
        # TODO: implement
        if self.aggregation == Aggregation.LAST:
            return headings[-1]
        elif self.aggregation == Aggregation.MEAN:
            return np.mean(headings)
        elif self.aggregation == Aggregation.SUM:
            return np.sum(headings)
        else:
            raise ValueError(f"Unknown aggregation mode: {self.aggregation}")

    # Public API (do not modify)
    def score(self, trajectory, goal,):
        """
        Compute G(v, omega) = alpha * Heading(v, omega).

        Parameters
        ----------
        trajectory : list[dict]
            Output of `calc_trajectory`. The first entry is the current state.
        goal : (x, y)
            Goal position in the world frame.

        Returns
        -------
        float
        """
        if len(trajectory) == 0:
            return 0.0

        headings = np.fromiter(
            (self.heading_at(s, goal) for s in trajectory),
            dtype=float,
            count=len(trajectory),
        )
        return self.alpha * self._aggregate(headings)

class DWAController:
    def __init__(self):
        self.heading_critic = HeadingCritic()

        # Set velocity limits, acceleration limits,
        # trajectory time step, and prediction horizon.

    def select_velocity(self, current_velocity, costmap, target):
        # 1. Calculate velocities reachable from current_velocity.
        reachable_velocity_samples = ...

        best_score = float("-inf")
        best_command = (0.0, 0.0)  # Stop if no safe trajectory is found.

        # 2. Simulate and evaluate each candidate.
        for v, omega in reachable_velocity_samples:
            trajectory = self.simulate_trajectory(v, omega)

            if self.trajectory_collides(trajectory, costmap):
                continue

            heading_score = self.heading_critic.score(trajectory, target)

            # Start with heading; add other scores as you develop.
            score = heading_score

            if score > best_score:
                best_score = score
                best_command = (v, omega)

        return best_command

    def simulate_trajectory(self, v, omega):
        # TODO: implement trajectory simulation

    def trajectory_collides(self, trajectory, costmap):
        # TODO: implement collision checking


class DWANode(Node):
    def __init__(self):
        super().__init__('dwa_controller')

        self.controller = DWAController()

        # Create costmap, path, and odometry subscriptions.
        # Create /cmd_vel publisher and control timer.
        self.score = (
            heading_weight * heading_score
            + speed_weight * self.speed_score(v)
        )

    def control_callback(self):
        # Get latest inputs, call self.controller.select_velocity(),
        # and publish the resulting command.
        pass

    def speed_score(self, v):
        return v  # Higher forward velocity gets a higher score.


def main(args=None):
    rclpy.init(args=args)
    node = DWANode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
