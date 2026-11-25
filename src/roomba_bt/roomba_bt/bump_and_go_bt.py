"""Lab 5: ROS 2 Bump and Go using a py_trees behavior tree.

Preserves the ROS topics and TwistStamped command type used in Lab 4.
"""

import math
import time

import py_trees
import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.node import Node
from sensor_msgs.msg import LaserScan


SUCCESS = py_trees.common.Status.SUCCESS
FAILURE = py_trees.common.Status.FAILURE
RUNNING = py_trees.common.Status.RUNNING

# Initial SIMULATION tuning. Re-evaluate speeds before using physical hardware.
FORWARD_SPEED = 0.2
BACKUP_SPEED = -0.25
TURN_SPEED = 0.3
OBSTACLE_HALF_ANGLE = math.radians(25)   # 50-degree front detection field
CLEARANCE_HALF_ANGLE = math.radians(15)  # 30-degree turn-clearance field
REAR_HALF_ANGLE = math.radians(15)


class RobotCondition(py_trees.behaviour.Behaviour):
    """Base class for conditions that read cached robot data."""

    def __init__(self, name, robot):
        super().__init__(name=name)
        self.robot = robot


class IsLidarAlive(RobotCondition):
    def update(self):
        last = self.robot.last_scan_time
        fresh = last is not None and (time.monotonic() - last) <= 0.5
        front_available = self.robot.front_distance is not None
        return SUCCESS if fresh and front_available else FAILURE


class IsObstacleAhead(RobotCondition):
    def update(self):
        distance = self.robot.front_distance
        return SUCCESS if distance is not None and distance <= 1.0 else FAILURE


class IsFrontSafe(RobotCondition):
    def update(self):
        distance = self.robot.front_distance
        return SUCCESS if distance is not None and distance > 1.0 else FAILURE


class IsRearBlocked(RobotCondition):
    def update(self):
        # Without rear LiDAR coverage, do not command reverse motion.
        distance = self.robot.rear_distance
        return SUCCESS if distance is None or distance <= 1.0 else FAILURE


class IsFrontClear(RobotCondition):
    def update(self):
        distance = self.robot.clearance_distance
        return SUCCESS if distance is not None and distance >= 4.0 else FAILURE


class RobotAction(py_trees.behaviour.Behaviour):
    def __init__(self, name, robot):
        super().__init__(name=name)
        self.robot = robot


class EmergencyStop(RobotAction):
    def update(self):
        self.robot.send_velocity(0.0, 0.0, 'LIDAR STOP')
        # RUNNING keeps the root sequence from advancing to driving.
        return RUNNING


class StopBackup(RobotAction):
    def update(self):
        self.robot.send_velocity(0.0, 0.0, 'REAR BLOCKED')
        return SUCCESS


class BackupTimed(RobotAction):
    def __init__(self, robot):
        super().__init__('BackupTimed', robot)
        self.start_time = None

    def initialise(self):
        self.start_time = time.monotonic()

    def update(self):
        if time.monotonic() - self.start_time >= 1.0:
            self.robot.send_velocity(0.0, 0.0, 'BACKUP COMPLETE')
            return SUCCESS
        self.robot.send_velocity(BACKUP_SPEED, 0.0, 'BACKUP')
        return RUNNING

    def terminate(self, new_status):
        if (new_status == py_trees.common.Status.INVALID
                and self.status == RUNNING):
            self.robot.send_velocity(0.0, 0.0, 'BACKUP INTERRUPTED')


class TurnInPlace(RobotAction):
    def update(self):
        self.robot.send_velocity(0.0, TURN_SPEED, 'TURN')
        return RUNNING

    def terminate(self, new_status):
        if new_status == py_trees.common.Status.INVALID:
            self.robot.send_velocity(0.0, 0.0, 'TURN STOPPED')


class DriveForward(RobotAction):
    def update(self):
        self.robot.send_velocity(FORWARD_SPEED, 0.0, 'FORWARD')
        return RUNNING

    def terminate(self, new_status):
        if new_status == py_trees.common.Status.INVALID:
            self.robot.send_velocity(0.0, 0.0, 'FORWARD INTERRUPTED')


def create_tree(robot):
    """Root Sequence: LiDAR safety -> obstacle handling -> drive forward."""
    safety = py_trees.composites.Selector(name='LiDAR Safety (?)', memory=False)
    safety.add_children([
        IsLidarAlive('IsLidarAlive?', robot),
        EmergencyStop('EmergencyStop', robot),
    ])

    rear_guard = py_trees.composites.Selector(name='Backup Safety (?)', memory=False)
    rear_blocked = py_trees.composites.Sequence(name='Rear Blocked (->)', memory=False)
    rear_blocked.add_children([
        IsRearBlocked('IsRearBlocked?', robot),
        StopBackup('StopBackup', robot),
    ])
    rear_guard.add_children([rear_blocked, BackupTimed(robot)])

    turning = py_trees.composites.Selector(name='Turn Until Clear (?)', memory=False)
    turning.add_children([
        IsFrontClear('IsFrontClear?', robot),
        TurnInPlace('TurnInPlace', robot),
    ])

    # Memory means the obstacle check is NOT repeated after backup starts.
    avoidance = py_trees.composites.Sequence(name='Avoidance (->)', memory=True)
    avoidance.add_children([
        IsObstacleAhead('IsObstacleAhead?', robot),
        rear_guard,
        turning,
    ])

    navigation = py_trees.composites.Selector(name='Obstacle Handling (?)', memory=False)
    navigation.add_children([
        avoidance,
        IsFrontSafe('IsFrontSafe?', robot),
    ])

    root = py_trees.composites.Sequence(name='Bump and Go (->)', memory=False)
    root.add_children([safety, navigation, DriveForward('DriveForward', robot)])
    return py_trees.trees.BehaviourTree(root)


class BumpAndGoBT(Node):
    def __init__(self):
        super().__init__('bump_and_go_bt')

        self.last_scan_time = None
        self.front_distance = None
        self.clearance_distance = None
        self.rear_distance = None
        self.last_motion = None

        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, 10
        )
        self.cmd_pub = self.create_publisher(
            TwistStamped, '/gobilda/cmd_vel', 10
        )

        self.tree = create_tree(self)
        self.timer = self.create_timer(0.05, self.tick_tree)  # 20 Hz
        self.get_logger().info('Lab 5 behavior tree started; waiting for LiDAR')

    @staticmethod
    def sector_distance(msg, sector_center, half_width=math.radians(15)):
        """Minimum usable range in a sector, using angles (never beam indices)."""
        values = []
        for index, range_value in enumerate(msg.ranges):
            angle = msg.angle_min + index * msg.angle_increment
            relative = math.atan2(
                math.sin(angle - sector_center),
                math.cos(angle - sector_center),
            )
            if abs(relative) > half_width or math.isnan(range_value):
                continue
            if range_value == float('inf'):
                # A +inf beam normally means no return / open space.
                values.append(float('inf'))
            elif math.isfinite(range_value):
                # Values below the sensor minimum are treated conservatively.
                values.append(0.0 if range_value < msg.range_min else range_value)
        return min(values) if values else None

    def scan_callback(self, msg):
        self.front_distance = self.sector_distance(
            msg, math.pi, half_width=OBSTACLE_HALF_ANGLE
        )
        self.clearance_distance = self.sector_distance(
            msg, math.pi, half_width=CLEARANCE_HALF_ANGLE
        )
        self.rear_distance = self.sector_distance(
            msg, 0.0, half_width=REAR_HALF_ANGLE
        )
        self.last_scan_time = time.monotonic()

    def send_velocity(self, linear_x, angular_z, motion):
        cmd = TwistStamped()
        cmd.twist.linear.x = float(linear_x)
        cmd.twist.angular.z = float(angular_z)
        self.cmd_pub.publish(cmd)
        if motion != self.last_motion:
            self.get_logger().info(motion)
            self.last_motion = motion

    def tick_tree(self):
        self.tree.tick()


def main(args=None):
    rclpy.init(args=args)
    node = BumpAndGoBT()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Ctrl+C can invalidate the ROS context before this block runs.
        # Avoid publishing through an invalid context (which caused the prior traceback).
        if rclpy.ok():
            node.send_velocity(0.0, 0.0, 'SHUTDOWN')
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
