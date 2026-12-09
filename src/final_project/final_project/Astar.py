import heapq
import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import PoseStamped
from tf2_ros import Buffer, TransformListener, TransformException

SQRT2 = math.sqrt(2.0)


class AStarPlanner:
    """Pure-Python A* over an OccupancyGrid. No ROS calls, so it can be unit-tested offline."""

    UNKNOWN = -1
    FREE = 0
    OCCUPIED = 100

    MOVES_STRAIGHT = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0)]
    MOVES_DIAGONAL = [(1, 1, SQRT2), (1, -1, SQRT2), (-1, 1, SQRT2), (-1, -1, SQRT2)]

    def __init__(self, inflation_radius=0.30, unknown_penalty=1.0, allow_diagonal=True):
        self.inflation_radius = inflation_radius
        self.unknown_penalty = unknown_penalty
        self.allow_diagonal = allow_diagonal
        self.moves = self.MOVES_STRAIGHT + (self.MOVES_DIAGONAL if allow_diagonal else [])

        # Filled in by prepare()
        self.width = self.height = 0
        self.resolution = 1.0
        self.origin_x = self.origin_y = 0.0
        self.grid = None      # flat list of cell values, index = my * width + mx
        self.blocked = None   # flat list of bools, same indexing

    # ------------------------------------------------------------------ grid setup
    def prepare(self, costmap):
        """Load a new OccupancyGrid and build the inflated obstacle mask."""
        info = costmap.info
        self.width, self.height = info.width, info.height
        self.resolution = info.resolution
        self.origin_x = info.origin.position.x
        self.origin_y = info.origin.position.y

        grid = np.asarray(costmap.data, dtype=np.int16).reshape(self.height, self.width)
        blocked = self._inflate(grid >= self.OCCUPIED)
        if self.unknown_penalty < 0:
            blocked |= grid == self.UNKNOWN

        # Flat Python lists are much faster than numpy for one-cell-at-a-time lookups in A*.
        self.grid = grid.ravel().tolist()
        self.blocked = blocked.ravel().tolist()

    def _inflate(self, occupied):
        """Mark every cell within inflation_radius of an occupied cell as blocked."""
        r = int(math.ceil(self.inflation_radius / self.resolution))
        blocked = occupied.copy()
        if r <= 0 or not occupied.any():
            return blocked
        h, w = occupied.shape
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if (dx == 0 and dy == 0) or dx * dx + dy * dy > r * r:
                    continue
                # blocked[y + dy, x + dx] |= occupied[y, x], done as one shifted-array OR
                blocked[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] |= \
                    occupied[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
        return blocked

    # ------------------------------------------------------------------ conversions
    def in_bounds(self, mx, my):
        return 0 <= mx < self.width and 0 <= my < self.height

    def world_to_map(self, x, y):
        """Metres in the costmap frame -> cell (mx, my), or None if outside the grid."""
        mx = math.floor((x - self.origin_x) / self.resolution)
        my = math.floor((y - self.origin_y) / self.resolution)
        return (mx, my) if self.in_bounds(mx, my) else None

    def map_to_world(self, mx, my):
        """Cell -> metres at the cell centre, in the costmap frame."""
        return (self.origin_x + (mx + 0.5) * self.resolution,
                self.origin_y + (my + 0.5) * self.resolution)

    def clip_to_map(self, x, y, from_x=0.0, from_y=0.0):
        """
        If (x, y) is outside the grid, slide it back along the line from (from_x, from_y)
        until it is one cell inside the edge. Lets the robot head toward a far goal.
        """
        margin = self.resolution
        x_min, y_min = self.origin_x + margin, self.origin_y + margin
        x_max = self.origin_x + self.width * self.resolution - margin
        y_max = self.origin_y + self.height * self.resolution - margin
        t = 1.0
        dx, dy = x - from_x, y - from_y
        if dx > 0: t = min(t, (x_max - from_x) / dx)
        if dx < 0: t = min(t, (x_min - from_x) / dx)
        if dy > 0: t = min(t, (y_max - from_y) / dy)
        if dy < 0: t = min(t, (y_min - from_y) / dy)
        t = max(t, 0.0)
        return from_x + t * dx, from_y + t * dy

    # ------------------------------------------------------------------ A* pieces
    def is_traversable(self, mx, my):
        return self.in_bounds(mx, my) and not self.blocked[my * self.width + mx]

    def step_cost(self, mx, my, base):
        if self.grid[my * self.width + mx] == self.UNKNOWN:
            return base * (1.0 + self.unknown_penalty)
        return base

    def get_neighbors(self, cell):
        x, y = cell
        for dx, dy, base in self.moves:
            nx, ny = x + dx, y + dy
            if not self.is_traversable(nx, ny):
                continue
            # No corner cutting: a diagonal step needs both side cells open.
            if dx and dy and not (self.is_traversable(x + dx, y) and self.is_traversable(x, y + dy)):
                continue
            yield (nx, ny), self.step_cost(nx, ny, base)

    def heuristic(self, cell, goal):
        dx = abs(goal[0] - cell[0])
        dy = abs(goal[1] - cell[1])
        if self.allow_diagonal:
            return dx + dy + (SQRT2 - 2.0) * min(dx, dy)   # octile distance
        return dx + dy                                      # Manhattan distance

    def nearest_traversable(self, cell, max_radius_m=1.0):
        """Breadth-first search for the closest open cell (used when start/goal sit in inflation)."""
        if cell is None:
            return None
        if self.is_traversable(*cell):
            return cell
        max_r = int(max_radius_m / self.resolution)
        sx, sy = cell
        seen = {cell}
        frontier = [cell]
        while frontier:
            nxt = []
            for x, y in frontier:
                for dx, dy, _ in self.MOVES_STRAIGHT:
                    c = (x + dx, y + dy)
                    if c in seen or not self.in_bounds(*c) or max(abs(c[0] - sx), abs(c[1] - sy)) > max_r:
                        continue
                    if self.is_traversable(*c):
                        return c
                    seen.add(c)
                    nxt.append(c)
            frontier = nxt
        return None

    def reconstruct_path(self, came_from, goal):
        path = [goal]
        while path[-1] in came_from:
            path.append(came_from[path[-1]])
        path.reverse()
        return path

    def plan(self, start, goal):
        """
        A* from start to goal (both cells). Returns a list of cells from start to goal,
        or None if no path exists. Call prepare() first.
        """
        if not (self.is_traversable(*start) and self.is_traversable(*goal)):
            return None

        g_score = {start: 0.0}
        came_from = {}
        closed = set()
        h0 = self.heuristic(start, goal)
        # Entries are (f, h, cell); ties on f go to the cell closer to the goal.
        open_set = [(h0, h0, start)]

        while open_set:
            _, _, cell = heapq.heappop(open_set)
            if cell in closed:
                continue
            if cell == goal:
                return self.reconstruct_path(came_from, goal)
            closed.add(cell)
            g = g_score[cell]
            for nb, cost in self.get_neighbors(cell):
                new_g = g + cost
                if new_g < g_score.get(nb, math.inf):
                    g_score[nb] = new_g
                    came_from[nb] = cell
                    h = self.heuristic(nb, goal)
                    heapq.heappush(open_set, (new_g + h, h, nb))
        return None


# ---------------------------------------------------------------------- 2-D TF helpers
def yaw_from_quaternion(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def apply_2d(tf2d, x, y):
    """Apply (tx, ty, yaw) to a point."""
    tx, ty, yaw = tf2d
    c, s = math.cos(yaw), math.sin(yaw)
    return tx + c * x - s * y, ty + s * x + c * y


class AStarNode(Node):
    def __init__(self):
        super().__init__('astar_planner')

        def param(name, default):
            return self.declare_parameter(name, default).value

        costmap_topic = param('costmap_topic', '/local_costmap')
        goal_topic = param('goal_topic', '/goal_pose')
        path_topic = param('path_topic', '/planned_path')
        self.path_frame = param('path_frame', 'odom')
        replan_rate = param('replan_rate', 2.0)
        self.goal_tolerance = param('goal_tolerance', 0.15)

        self.planner = AStarPlanner(
            inflation_radius=param('inflation_radius', 0.30),
            unknown_penalty=param('unknown_penalty', 1.0),
            allow_diagonal=param('allow_diagonal', True),
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.latest_costmap = None
        self.goal = None  # PoseStamped, cleared when reached

        self.create_subscription(OccupancyGrid, costmap_topic, self.costmap_callback, 10)
        self.create_subscription(PoseStamped, goal_topic, self.goal_callback, 10)
        self.path_pub = self.create_publisher(Path, path_topic, 10)
        self.create_timer(1.0 / replan_rate, self.plan_and_publish)

        self.get_logger().info(
            f'A* planner ready: {costmap_topic} + {goal_topic} -> {path_topic} (frame: {self.path_frame})')

    # ------------------------------------------------------------------ callbacks
    def costmap_callback(self, msg):
        self.latest_costmap = msg

    def goal_callback(self, msg):
        self.goal = msg
        p = msg.pose.position
        self.get_logger().info(f'New goal ({p.x:.2f}, {p.y:.2f}) in "{msg.header.frame_id}"')
        self.plan_and_publish()

    # ------------------------------------------------------------------ TF
    def lookup_2d(self, target, source, stamp=None):
        """(tx, ty, yaw) taking points from `source` into `target`; tries `stamp`, then latest."""
        if target == source:
            return (0.0, 0.0, 0.0)
        times = ([Time.from_msg(stamp)] if stamp is not None else []) + [Time()]
        err = None
        for when in times:
            try:
                tf = self.tf_buffer.lookup_transform(target, source, when)
                t = tf.transform.translation
                return (t.x, t.y, yaw_from_quaternion(tf.transform.rotation))
            except TransformException as e:
                err = e
        self.get_logger().warn(f'No transform {source} -> {target}: {err}', throttle_duration_sec=2.0)
        return None

    # ------------------------------------------------------------------ main loop
    def plan_and_publish(self):
        if self.latest_costmap is None or self.goal is None:
            return
        cm = self.latest_costmap
        cm_frame = cm.header.frame_id
        goal_frame = self.goal.header.frame_id or self.path_frame

        # 1. Goal into the costmap frame. The robot (LiDAR) is at (0, 0) of that frame.
        tf_goal = self.lookup_2d(cm_frame, goal_frame, cm.header.stamp)
        if tf_goal is None:
            return
        gx, gy = apply_2d(tf_goal, self.goal.pose.position.x, self.goal.pose.position.y)

        if math.hypot(gx, gy) <= self.goal_tolerance:
            self.get_logger().info('Goal reached.')
            self.goal = None
            self.publish_path([])
            return

        # 2. Cells for start and goal (goal is pulled inside the grid if it is off the map).
        self.planner.prepare(cm)
        start = self.planner.nearest_traversable(self.planner.world_to_map(0.0, 0.0))
        goal = self.planner.nearest_traversable(
            self.planner.world_to_map(*self.planner.clip_to_map(gx, gy)))

        # 3. Run A*.
        cells = self.planner.plan(start, goal) if (start and goal) else None
        if not cells:
            self.get_logger().warn('No path found; publishing empty path (stop).', throttle_duration_sec=2.0)
            self.publish_path([])
            return

        # 4. Cells -> metres in the costmap frame -> path_frame.
        tf_path = self.lookup_2d(self.path_frame, cm_frame, cm.header.stamp)
        if tf_path is None:
            return
        points = [apply_2d(tf_path, *self.planner.map_to_world(*c)) for c in cells]
        self.publish_path(points)

    def publish_path(self, points):
        msg = Path()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.path_frame
        for i, (x, y) in enumerate(points):
            # Orientation points along the path (toward the next point; last one keeps the previous).
            if len(points) > 1:
                a, b = (points[i], points[i + 1]) if i + 1 < len(points) else (points[i - 1], points[i])
                yaw = math.atan2(b[1] - a[1], b[0] - a[0])
            else:
                yaw = 0.0
            pose = PoseStamped()
            pose.header = msg.header
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.orientation.z = math.sin(yaw / 2.0)
            pose.pose.orientation.w = math.cos(yaw / 2.0)
            msg.poses.append(pose)
        self.path_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = AStarNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
