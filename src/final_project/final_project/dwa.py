import math
from enum import Enum

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rcl_interfaces.msg import ParameterDescriptor
from geometry_msgs.msg import Twist, PoseStamped, Point
from nav_msgs.msg import OccupancyGrid, Path, Odometry
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import Buffer, TransformListener, TransformException

DEFAULTS = {
    # topics and frames
    'costmap_topic': '/local_costmap',
    'path_topic': '/planned_path',
    'odom_topic': '/odom',
    'cmd_vel_topic': '/cmd_vel',
    'base_frame': 'base_link',
    'publish_debug': True,
    # robot limits (measure / check these for the GoBilda)
    'max_speed': 0.30,        # m/s
    'min_speed': 0.0,         # m/s (0 = no reversing)
    'max_yaw_rate': 1.5,      # rad/s
    'max_accel': 0.5,         # m/s^2
    'max_yaw_accel': 2.0,     # rad/s^2
    'robot_radius': 0.25,     # m, half the robot's widest dimension + a little margin
    # sampling and prediction
    'control_rate': 10.0,     # Hz
    'v_samples': 7,
    'w_samples': 21,
    'sim_time': 2.0,          # s, prediction horizon T
    'sim_dt': 0.1,            # s, integration step
    # scoring
    'heading_weight': 1.0,
    'clearance_weight': 0.6,
    'speed_weight': 0.4,
    'clearance_max': 1.0,     # m, clearance beyond this scores the same
    'heading_aggregation': 'mean',
    # path following
    'lookahead': 0.6,         # m, how far along the A* path to aim
    'goal_tolerance': 0.15,   # m
    'path_timeout': 2.0,      # s, stop if no path has arrived for this long
}


# =============================================================================== critics
class Aggregation(str, Enum):
    LAST = "last"
    MEAN = "mean"
    SUM = "sum"


class HeadingCritic:
    """
    Scores a trajectory by how well the robot's heading points at the goal.

    Per pose i:
        goal_dir_i = normalize((goal_x - x_i), (goal_y - y_i))
        facing_i   = (cos(theta_i), sin(theta_i))     # ROS convention: yaw measured from +x
        heading_i  = dot(facing_i, goal_dir_i)        # in [-1, 1]

    Trajectory score:
        G = alpha * aggregate(heading_0 ... heading_T)
    """

    def __init__(self, alpha=1.0, aggregation=Aggregation.MEAN):
        self.alpha = alpha
        self.aggregation = Aggregation(aggregation)

    def heading_at(self, state, goal, eps=1e-6):
        x, y, theta = state
        goal_x, goal_y = goal
        dx = goal_x - x
        dy = goal_y - y
        dist = np.hypot(dx, dy)
        if dist < eps:
            return 1.0
        facing = (math.cos(theta), math.sin(theta))
        goal_dir = (dx / dist, dy / dist)
        return float(np.clip(np.dot(facing, goal_dir), -1.0, 1.0))

    def _aggregate(self, headings):
        if self.aggregation == Aggregation.LAST:
            return headings[-1]
        elif self.aggregation == Aggregation.MEAN:
            return np.mean(headings)
        elif self.aggregation == Aggregation.SUM:
            return np.sum(headings)
        raise ValueError(f"Unknown aggregation mode: {self.aggregation}")

    def score(self, trajectory, goal):
        """trajectory: list of (x, y, theta) tuples; the first entry is the current state."""
        if len(trajectory) == 0:
            return 0.0
        headings = np.fromiter((self.heading_at(s, goal) for s in trajectory),
                               dtype=float, count=len(trajectory))
        return float(self.alpha * self._aggregate(headings))


# =============================================================================== controller
class DWAController:
    """Pure DWA math, no ROS calls. Everything is in the robot frame: robot at (0, 0), facing +x."""

    def __init__(self, max_speed=0.30, min_speed=0.0, max_yaw_rate=1.5, max_accel=0.5,
                 max_yaw_accel=2.0, robot_radius=0.25, control_dt=0.1, v_samples=7, w_samples=21,
                 sim_time=2.0, sim_dt=0.1, heading_weight=1.0, clearance_weight=0.6,
                 speed_weight=0.4, clearance_max=1.0, heading_aggregation='mean'):
        # Velocity and acceleration limits
        self.max_speed, self.min_speed = max_speed, min_speed
        self.max_yaw_rate = max_yaw_rate
        self.max_accel, self.max_yaw_accel = max_accel, max_yaw_accel
        self.robot_radius = robot_radius
        # Sampling, time step and prediction horizon
        self.control_dt = control_dt
        self.v_samples, self.w_samples = int(v_samples), int(w_samples)
        self.sim_dt = sim_dt
        self.n_steps = max(1, int(round(sim_time / sim_dt)))
        # Scoring
        self.heading_critic = HeadingCritic(alpha=heading_weight, aggregation=heading_aggregation)
        self.clearance_weight = clearance_weight
        self.speed_weight = speed_weight
        self.clearance_max = clearance_max
        # Filled by select_velocity() for visualization: (trajectory, score or None if rejected)
        self.last_candidates = []
        self.last_best = None

    # ---------------------------------------------------------------- step 1: dynamic window
    def reachable_velocity_samples(self, v, w):
        dv = self.max_accel * self.control_dt
        dw = self.max_yaw_accel * self.control_dt
        v_lo, v_hi = max(self.min_speed, v - dv), min(self.max_speed, v + dv)
        w_lo, w_hi = max(-self.max_yaw_rate, w - dw), min(self.max_yaw_rate, w + dw)
        if v_lo > v_hi:  # currently faster than allowed: slow down as hard as possible
            v_lo = v_hi = max(self.min_speed, min(self.max_speed, v - dv))
        vs = np.linspace(v_lo, v_hi, self.v_samples) if v_hi > v_lo else [v_lo]
        ws = np.linspace(w_lo, w_hi, self.w_samples) if w_hi > w_lo else [w_lo]
        return [(float(a), float(b)) for a in vs for b in ws]

    # ---------------------------------------------------------------- step 2: prediction
    def simulate_trajectory(self, v, omega):
        """Unicycle model from the robot's current pose (0, 0, 0). Returns [(x, y, theta), ...]."""
        x = y = th = 0.0
        trajectory = [(x, y, th)]
        for _ in range(self.n_steps):
            x += v * math.cos(th) * self.sim_dt
            y += v * math.sin(th) * self.sim_dt
            th += omega * self.sim_dt
            trajectory.append((x, y, th))
        return trajectory

    # ---------------------------------------------------------------- step 3: safety
    @staticmethod
    def clearance(trajectory, obstacles):
        """Smallest distance (m) between any pose on the trajectory and any obstacle point."""
        if obstacles is None or len(obstacles) == 0:
            return math.inf
        pts = np.asarray(trajectory, dtype=float)[:, :2]
        d2 = ((pts[:, None, :] - obstacles[None, :, :]) ** 2).sum(axis=2)
        return float(math.sqrt(d2.min()))

    def trajectory_collides(self, clearance, start_clearance):
        # Normally: closer than robot_radius is a collision. If the robot is already closer
        # than that (e.g. it stopped next to a wall), allow anything that doesn't get closer,
        # so it can turn or back away instead of freezing.
        return clearance < min(self.robot_radius, start_clearance - 1e-3)

    def admissible(self, v, clearance, start_clearance):
        """Fox et al. V_a: v must be low enough to stop before the nearest obstacle."""
        if start_clearance < self.robot_radius:
            return True
        free = max(clearance - self.robot_radius, 0.0)
        return v <= math.sqrt(2.0 * free * self.max_accel) + 1e-9

    # ---------------------------------------------------------------- step 4: scoring
    def speed_score(self, v):
        return v / self.max_speed if self.max_speed > 0 else 0.0  # in [0, 1]

    def clearance_score(self, clearance):
        return min(clearance, self.clearance_max) / self.clearance_max  # in [0, 1]

    # ---------------------------------------------------------------- full cycle
    def select_velocity(self, current_velocity, obstacles, target):
        """
        current_velocity: (v, w) now.  obstacles: N x 2 array of obstacle points (robot frame).
        target: (x, y) to steer toward (robot frame). Returns the best (v, w); (0, 0) if none is safe.
        """
        v0, w0 = current_velocity
        start_clearance = self.clearance([(0.0, 0.0, 0.0)], obstacles)

        best_score = float("-inf")
        best_command = (0.0, 0.0)  # Stop if no safe trajectory is found.
        self.last_candidates, self.last_best = [], None

        for v, omega in self.reachable_velocity_samples(v0, w0):
            trajectory = self.simulate_trajectory(v, omega)
            clear = self.clearance(trajectory, obstacles)

            if self.trajectory_collides(clear, start_clearance) or not self.admissible(v, clear, start_clearance):
                self.last_candidates.append((trajectory, None))
                continue

            score = (self.heading_critic.score(trajectory, target)
                     + self.clearance_weight * self.clearance_score(clear)
                     + self.speed_weight * self.speed_score(v))
            self.last_candidates.append((trajectory, score))

            if score > best_score:
                best_score = score
                best_command = (v, omega)
                self.last_best = trajectory

        return best_command


# =============================================================================== ROS node
def yaw_from_quaternion(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class DWANode(Node):
    def __init__(self):
        super().__init__('dwa_controller')
        p = {k: self.declare_parameter(k, v, ParameterDescriptor(dynamic_typing=True)).value
             for k, v in DEFAULTS.items()}
        self.p = p

        self.controller = DWAController(
            max_speed=float(p['max_speed']), min_speed=float(p['min_speed']),
            max_yaw_rate=float(p['max_yaw_rate']), max_accel=float(p['max_accel']),
            max_yaw_accel=float(p['max_yaw_accel']), robot_radius=float(p['robot_radius']),
            control_dt=1.0 / float(p['control_rate']), v_samples=int(p['v_samples']),
            w_samples=int(p['w_samples']), sim_time=float(p['sim_time']), sim_dt=float(p['sim_dt']),
            heading_weight=float(p['heading_weight']), clearance_weight=float(p['clearance_weight']),
            speed_weight=float(p['speed_weight']), clearance_max=float(p['clearance_max']),
            heading_aggregation=str(p['heading_aggregation']),
        )
        self.base_frame = p['base_frame']
        # Only obstacles this close can matter within one prediction horizon.
        self.obstacle_range = (float(p['max_speed']) * float(p['sim_time'])
                               + float(p['clearance_max']) + float(p['robot_radius']))

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.costmap = None
        self.path = None
        self.path_received = None
        self.current_velocity = None
        self.last_cmd = (0.0, 0.0)

        self.create_subscription(OccupancyGrid, p['costmap_topic'], self.costmap_callback, 10)
        self.create_subscription(Path, p['path_topic'], self.path_callback, 10)
        self.create_subscription(Odometry, p['odom_topic'], self.odom_callback, 10)
        self.cmd_pub = self.create_publisher(Twist, p['cmd_vel_topic'], 10)
        self.best_pub = self.create_publisher(Path, '/dwa/best_trajectory', 10)
        self.cand_pub = self.create_publisher(MarkerArray, '/dwa/candidates', 10)
        self.create_timer(1.0 / float(p['control_rate']), self.control_callback)
        self.get_logger().info(f"DWA ready: {p['path_topic']} + {p['costmap_topic']} -> {p['cmd_vel_topic']}")

    # ------------------------------------------------------------------ callbacks
    def costmap_callback(self, msg):
        self.costmap = msg

    def path_callback(self, msg):
        self.path = msg
        self.path_received = self.get_clock().now()

    def odom_callback(self, msg):
        self.current_velocity = (msg.twist.twist.linear.x, msg.twist.twist.angular.z)

    # ------------------------------------------------------------------ TF
    def lookup_2d(self, target, source):
        """(tx, ty, yaw) taking points from `source` into `target`, latest available."""
        if target == source:
            return (0.0, 0.0, 0.0)
        try:
            tf = self.tf_buffer.lookup_transform(target, source, Time())
        except TransformException as e:
            self.get_logger().warn(f'No transform {source} -> {target}: {e}', throttle_duration_sec=2.0)
            return None
        t = tf.transform.translation
        return (t.x, t.y, yaw_from_quaternion(tf.transform.rotation))

    @staticmethod
    def transform_points(tf2d, pts):
        tx, ty, yaw = tf2d
        c, s = math.cos(yaw), math.sin(yaw)
        x, y = pts[:, 0], pts[:, 1]
        return np.column_stack((tx + c * x - s * y, ty + s * x + c * y))

    # ------------------------------------------------------------------ inputs in robot frame
    def obstacles_in_base(self):
        """Occupied costmap cells as an N x 2 array in base_frame, limited to obstacle_range."""
        cm = self.costmap
        tf2d = self.lookup_2d(self.base_frame, cm.header.frame_id)
        if tf2d is None:
            return None
        data = np.asarray(cm.data, dtype=np.int16)
        idx = np.flatnonzero(data >= 100)
        if idx.size == 0:
            return np.zeros((0, 2))
        res, w = cm.info.resolution, cm.info.width
        o = cm.info.origin.position
        cells = np.column_stack((o.x + (idx % w + 0.5) * res, o.y + (idx // w + 0.5) * res))
        pts = self.transform_points(tf2d, cells)
        return pts[np.hypot(pts[:, 0], pts[:, 1]) <= self.obstacle_range]

    def target_in_base(self):
        """
        Look-ahead point on the A* path, in base_frame. Returns None to mean "stop":
        no path, empty path (goal reached / no route), stale path, or already at the goal.
        """
        if self.path is None or len(self.path.poses) == 0:
            return None
        age = (self.get_clock().now() - self.path_received).nanoseconds * 1e-9
        if age > float(self.p['path_timeout']):
            self.get_logger().warn('Path is stale; stopping.', throttle_duration_sec=2.0)
            return None
        tf2d = self.lookup_2d(self.base_frame, self.path.header.frame_id)
        if tf2d is None:
            return None
        pts = np.array([(ps.pose.position.x, ps.pose.position.y) for ps in self.path.poses])
        pts = self.transform_points(tf2d, pts)
        dist = np.hypot(pts[:, 0], pts[:, 1])

        if dist[-1] <= float(self.p['goal_tolerance']):
            return None
        nearest = int(np.argmin(dist))
        ahead = np.flatnonzero(dist[nearest:] >= float(self.p['lookahead']))
        i = nearest + int(ahead[0]) if ahead.size else len(pts) - 1
        return float(pts[i, 0]), float(pts[i, 1])

    # ------------------------------------------------------------------ main loop
    def control_callback(self):
        cmd = (0.0, 0.0)
        target = self.target_in_base()
        if target is not None and self.costmap is not None:
            obstacles = self.obstacles_in_base()
            if obstacles is not None:
                velocity = self.current_velocity if self.current_velocity is not None else self.last_cmd
                cmd = self.controller.select_velocity(velocity, obstacles, target)
        else:
            self.controller.last_candidates, self.controller.last_best = [], None
        self.publish_cmd(cmd)
        if self.p['publish_debug']:
            self.publish_debug()

    def publish_cmd(self, cmd):
        msg = Twist()
        msg.linear.x = float(cmd[0])
        msg.angular.z = float(cmd[1])
        self.cmd_pub.publish(msg)
        self.last_cmd = cmd

    def publish_debug(self):
        stamp = self.get_clock().now().to_msg()
        best = Path()
        best.header.stamp, best.header.frame_id = stamp, self.base_frame
        for x, y, th in (self.controller.last_best or []):
            ps = PoseStamped()
            ps.header = best.header
            ps.pose.position.x, ps.pose.position.y = float(x), float(y)
            ps.pose.orientation.z, ps.pose.orientation.w = math.sin(th / 2.0), math.cos(th / 2.0)
            best.poses.append(ps)
        self.best_pub.publish(best)

        markers = MarkerArray()
        clear_all = Marker()
        clear_all.action = Marker.DELETEALL
        markers.markers.append(clear_all)
        scores = [s for _, s in self.controller.last_candidates if s is not None]
        lo, hi = (min(scores), max(scores)) if scores else (0.0, 1.0)
        for i, (traj, score) in enumerate(self.controller.last_candidates):
            m = Marker()
            m.header.stamp, m.header.frame_id = stamp, self.base_frame
            m.ns, m.id, m.type, m.action = 'dwa_candidates', i, Marker.LINE_STRIP, Marker.ADD
            m.pose.orientation.w = 1.0
            m.scale.x = 0.01
            if score is None:
                m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.2, 0.2, 0.35
            else:
                k = (score - lo) / (hi - lo) if hi > lo else 1.0
                m.color.r, m.color.g, m.color.b, m.color.a = 0.1, 0.4 + 0.6 * k, 0.2, 0.4 + 0.5 * k
            if traj is self.controller.last_best:
                m.scale.x = 0.03
                m.color.r, m.color.g, m.color.b, m.color.a = 0.1, 0.4, 1.0, 1.0
            m.points = [Point(x=float(x), y=float(y), z=0.0) for x, y, _ in traj]
            markers.markers.append(m)
        self.cand_pub.publish(markers)

    def stop(self):
        self.publish_cmd((0.0, 0.0))


def main(args=None):
    rclpy.init(args=args)
    node = DWANode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.stop()  # never leave the robot driving
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
