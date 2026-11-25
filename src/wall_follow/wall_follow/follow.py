import math
import time
import py_trees
import rclpy
import numpy as np
from geometry_msgs.msg import TwistStamped
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from py_trees.common import Status

SUCCESS = py_trees.common.Status.SUCCESS
FAILURE = py_trees.common.Status.FAILURE
RUNNING = py_trees.common.Status.RUNNING

# Initial SIMULATION tuning.
FORWARD_SPEED = 0.3
TURN_SPEED = 0.3
LIDAR_YAW = math.pi

# Lidar frame: x forward, y left, so the right side is negative angles
RIGHT_SECTOR = (np.deg2rad(-120), np.deg2rad(-30))
PARALLEL_TOL = math.radians(30)

def wall_is_parallel(wall):
    if wall is None:
        return False
    angle, _ = wall_heading(wall)
    return abs(angle) < PARALLEL_TOL

def wall_heading(wall):
    """Wall angle vs. robot heading (rad, + = tilts left) and distance (m)."""
    a, b, c, _ = wall
    dx, dy = b, -a
    if dx < 0:
        dx, dy = -dx, -dy
    return math.atan2(dy, dx), abs(c)

def ransac_line_fitting(x, y, max_iters=100, threshold=0.05):
        x, y = x.flatten(), y.flatten()
        n = len(x)
        best_model, max_inliers = None, 0

        for _ in range(max_iters):
            i, j = np.random.choice(n, 2, replace=False)
            x1, y1, x2, y2 = x[i], y[i], x[j], y[j]

            # Line through the two points in normal form: a*x + b*y + c = 0
            a, b = y1 - y2, x2 - x1
            norm = np.hypot(a, b)
            if norm == 0:                  # identical points
                continue
            a, b = a / norm, b / norm
            c = -(a * x1 + b * y1)

            distances = np.abs(a * x + b * y + c)   # already orthogonal distance
            inliers = np.sum(distances < threshold)

            if inliers > max_inliers:
                max_inliers = inliers
                best_model = (a, b, c)

        return best_model, max_inliers

def fit_right_wall(scan, max_dist=1.5, threshold=0.05, min_inliers=15):
    """Return (a, b, c, n_inliers) for the wall on the right, or None."""

    ranges = np.asarray(scan.ranges)
    raw = scan.angle_min + np.arange(len(ranges)) * scan.angle_increment
    angles = np.arctan2(np.sin(raw - LIDAR_YAW), np.cos(raw - LIDAR_YAW))

    valid = (
        np.isfinite(ranges)
        & (ranges > scan.range_min)
        & (ranges < max_dist)
        & (angles > RIGHT_SECTOR[0])
        & (angles < RIGHT_SECTOR[1])
    )
    if np.sum(valid) < min_inliers:
        return None

    x = ranges[valid] * np.cos(angles[valid])
    y = ranges[valid] * np.sin(angles[valid])

    model, n_inliers = ransac_line_fitting(x, y, max_iters=50, threshold=threshold)
    if model is None or n_inliers < min_inliers:
        return None
    return (*model, n_inliers)


class RobotCondition(py_trees.behaviour.Behaviour):
    """Base class for conditions that read cached robot data."""
    def __init__(self, name, robot):
        super().__init__(name=name)
        self.robot = robot

class IsLidarAlive(RobotCondition):
    def update(self):
        last = self.robot.last_scan_time
        fresh = last is not None and (time.monotonic() - last) <= 0.5
        return SUCCESS if fresh else FAILURE

class IsNoWall(RobotCondition):
    def update(self):
        if not wall_is_parallel(self.robot.right_wall):
            return SUCCESS
        return FAILURE

class IsOutsideCorner(RobotCondition):
    def update(self):
        if self.robot.past_corner:
            return SUCCESS
        return FAILURE

class TurnedCorner(RobotCondition):
    def update(self):
        if wall_is_parallel(self.robot.right_wall):
            return SUCCESS
        return FAILURE


class RobotAction(py_trees.behaviour.Behaviour):
    def __init__(self, name, robot):
        super().__init__(name=name)
        self.robot = robot

class Follow_Wall(RobotAction):
    DESIRED_DIST = 0.5     # m from wall
    K_HEADING = 1.5        # rad/s per rad of heading error
    K_DIST = 1.0           # rad of heading offset per m of distance error
    MAX_ANGULAR = 1.0      # rad/s

    def initialise(self):
        self.robot.past_corner = False

    def update(self):
        scan = self.robot.scan
        if scan is None:
            return RUNNING

        wall = self.robot.right_wall
        if wall is None:
            self.robot.send_velocity(0.0, 0.0, 'Stopped!')
            return FAILURE          # lost the wall

        a, b, c, _ = wall

        # Wall direction, pointing forward
        dx, dy = b, -a
        if dx < 0:
            dx, dy = -dx, -dy
        wall_angle = np.arctan2(dy, dx)      # + means wall tilts left of robot heading

        # Positive = too far from wall
        dist_error = abs(c) - self.DESIRED_DIST

        # Aim slightly toward the wall if too far, away if too close
        offset = np.clip(self.K_DIST * dist_error, -0.5, 0.5)
        angular = self.K_HEADING * (wall_angle - offset)
        angular = float(np.clip(angular, -self.MAX_ANGULAR, self.MAX_ANGULAR))

        # Slow down in sharp corrections
        linear = FORWARD_SPEED * max(0.3, 1.0 - abs(angular) / self.MAX_ANGULAR)

        self.robot.send_velocity(linear, angular, 'Following wall!')
        return RUNNING

    def terminate(self, new_status):
        self.robot.send_velocity(0.0, 0.0, f'Follow_Wall stopped ({new_status.name})') # stop if the tree preempts this

class DrivePastCorner(RobotAction):
    DRIVE_TIME = 1.0

    def initialise(self):
        self.start_time = time.monotonic()
    
    def update(self):
        if time.monotonic() - self.start_time < self.DRIVE_TIME:
            self.robot.send_velocity(FORWARD_SPEED, 0.0, 'Driving past corner!')
            return RUNNING
        self.robot.past_corner = True
        return SUCCESS

class TurnCorner(RobotAction):
    TIME_LIMIT = 2.62

    def initialise(self):
        self.start_time = time.monotonic()

    def update(self):
        # Perform arc turn after passing corner
        if time.monotonic() - self.start_time < self.TIME_LIMIT:
            self.robot.send_velocity(FORWARD_SPEED/2, -TURN_SPEED*2.0, 'Making arc turn!')
            return RUNNING
        return SUCCESS
    
    def terminate(self, new_status):
        self.robot.send_velocity(0.0, 0.0, f'TurnCorner stopped ({new_status.name})') # stop if the tree preempts this

def create_tree(robot):

    wallCheck = py_trees.composites.Selector(name='Wall Check', memory=False)
    wallCheck.add_children([
        IsNoWall('IsNoWall', robot),
        Follow_Wall('Follow Wall', robot),
    ])

    outside = py_trees.composites.Selector(name='Outside Corner?', memory=False)
    outside.add_children([
        IsOutsideCorner('IsOutsideCorner?', robot),
        DrivePastCorner('DrivePastCorner', robot),
    ])

    turning = py_trees.composites.Selector(name='Turn Until Clear (?)', memory=True)
    turning.add_children([
        TurnedCorner('TurnedCorner', robot),
        TurnCorner('TurnCorner', robot),
    ])

    cornerCheck = py_trees.composites.Sequence(name='Corner Check', memory=False)
    cornerCheck.add_children([outside, turning])

    movement = py_trees.composites.Sequence(name='Movement', memory=True)
    movement.add_children([wallCheck, cornerCheck])

    root = py_trees.composites.Sequence(name='Wall Follower (->)', memory=False)
    root.add_children([IsLidarAlive('IsLidarAlive?', robot), movement])
    return py_trees.trees.BehaviourTree(root)


class WallFollower(Node):
    def __init__(self):
        super().__init__('wall_follower')

        self.last_scan_time = None
        self.last_motion = None
        self.scan = None
        self.right_wall = None
        self.past_corner = False
        self.no_wall_count = 0

        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, 10
        )

        self.cmd_pub = self.create_publisher(
            TwistStamped, '/gobilda/cmd_vel', 10
        )

        self.tree = create_tree(self)
        self.timer = self.create_timer(0.05, self.tick_tree)  # 20 Hz
        self.get_logger().info('Lab 6 behavior tree started; waiting for LiDAR')

    def scan_callback(self, msg):
        self.last_scan_time = time.monotonic()
        self.scan = msg

        wall = fit_right_wall(msg)
        if wall is None:
            self.no_wall_count += 1
            if self.no_wall_count >= 4:
                self.right_wall = None
        else:
            self.no_wall_count = 0
            self.right_wall = wall
        
    def send_velocity(self, linear_x, angular_z, motion):
        cmd = TwistStamped()
        cmd.twist.linear.x = float(linear_x)
        cmd.twist.angular.z = float(angular_z)
        self.cmd_pub.publish(cmd)
        if motion != self.last_motion:
            self.get_logger().info(motion)
            self.last_motion = motion

    def odom_callback(self, msg):
        q = msg.pose.pose.orientation
        self.yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )

    def tick_tree(self):
        self.tree.tick()
        self.get_logger().info(
        '\n' + py_trees.display.unicode_tree(self.tree.root, show_status=True),
        throttle_duration_sec=1.0,
        )


def main(args=None):
    rclpy.init(args=args)
    node = WallFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.send_velocity(0.0, 0.0, 'SHUTDOWN')
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
