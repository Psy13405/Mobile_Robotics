import heapq
import math

import rclpy
from rclpy.node import Node

from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import PoseStamped


class AStarPlanner:
    def __init__(self):
        # Adjust these to match your costmap conventions.
        self.UNKNOWN = -1
        self.BLOCKED = 100

    def world_to_map(self, x, y, costmap):
        """
        Convert a position in the costmap's frame, in meters,
        into a grid cell (mx, my).

        Return None if the position is outside the grid.
        """
        # TODO:
        # 1. Use costmap.info.origin and resolution.
        # 2. Convert x, y to integer cell indices with floor().
        # 3. Check the grid bounds.
        pass

    def map_to_world(self, mx, my, costmap):
        """
        Convert a grid cell to the center of that cell, in meters,
        expressed in the costmap's frame.
        """
        # TODO: Use origin, resolution, and a half-cell offset.
        pass

    def is_traversable(self, mx, my, costmap):
        """
        Return True if the cell is inside the grid and can be used.

        Initial policy:
        - Unknown cells are blocked.
        - Cells with value 100 are blocked.
        """
        # TODO:
        # 1. Check bounds.
        # 2. Read costmap.data[my * width + mx].
        # 3. Apply the unknown and blocked policies.
        pass

    def get_neighbors(self, cell, costmap):
        """
        Return traversable neighboring cells and their movement costs.

        Start with 4 neighbors: up, down, left, right.
        Each movement costs 1.0 cell.
        """
        # TODO: Generate neighbors and filter with is_traversable().
        pass

    def heuristic(self, cell, goal):
        """
        Estimate remaining distance to the goal.

        Manhattan distance works with 4-directional movement.
        """
        x, y = cell
        goal_x, goal_y = goal
        return abs(goal_x - x) + abs(goal_y - y)

    def reconstruct_path(self, came_from, goal):
        """
        Follow parent cells from goal back to start.

        Return cells ordered from start to goal.
        """
        # TODO: Follow came_from and reverse the resulting list.
        pass

    def plan(self, costmap, start, goal):
        """
        Find a path from start to goal.

        start and goal are grid cells: (mx, my).
        Return a list of grid cells, or None if no path exists.
        """
        # TODO: Reject start or goal if they are not traversable.

        # Priority queue entries: (estimated_total_cost, cell)
        open_set = []

        # Best known cost from start to each cell.
        g_score = {start: 0.0}

        # Parent of each visited cell.
        came_from = {}

        # TODO: Push start into open_set with heapq.heappush().
        # TODO: While open_set is not empty:
        #   1. Pop the cell with the lowest estimated total cost.
        #   2. If it is the goal, reconstruct and return the path.
        #   3. Examine its traversable neighbors.
        #   4. If a cheaper route to a neighbor is found:
        #      - Update came_from and g_score.
        #      - Push the neighbor with f = g + heuristic.
        #
        # Return None if no path is found.
        pass


class AStarNode(Node):
    def __init__(self):
        super().__init__('astar_planner')

        self.planner = AStarPlanner()
        self.latest_costmap = None
        self.latest_goal = None

        self.costmap_sub = self.create_subscription(
            OccupancyGrid,
            '/local_costmap',
            self.costmap_callback,
            10,
        )

        # Replace this topic with the goal topic used in your setup.
        self.goal_sub = self.create_subscription(
            PoseStamped,
            '/goal_pose',
            self.goal_callback,
            10,
        )

        self.path_pub = self.create_publisher(Path, '/planned_path', 10)

        # TODO: Set up TF and a timer, or another trigger for replanning.
        # TODO: Get the robot pose in the costmap frame.

    def costmap_callback(self, msg):
        self.latest_costmap = msg

    def goal_callback(self, msg):
        self.latest_goal = msg

    def plan_and_publish(self):
        """
        Transform the robot pose and goal into the costmap frame,
        run A*, and publish the resulting path.
        """
        if self.latest_costmap is None or self.latest_goal is None:
            return

        # TODO:
        # 1. Transform robot pose and goal into the costmap frame.
        # 2. Convert both positions to cells with world_to_map().
        # 3. Run self.planner.plan(...).
        # 4. Convert path cells back to positions with map_to_world().
        # 5. Populate and publish a nav_msgs/Path.
        pass


def main(args=None):
    rclpy.init(args=args)
    node = AStarNode()

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()