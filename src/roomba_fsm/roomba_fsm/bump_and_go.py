import rclpy
import math

from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import TwistStamped

class BumpAndGo(Node):

    def __init__(self):
        super().__init__('bump_and_go')

        self.get_logger().info('Bump and Go node started')

	# Subscribe to LaserScan topic for LiDAR data
        self.scan_sub = self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_callback,
            10
        )

	# Publish movement data to cmd_vel topic
        self.cmd_pub = self.create_publisher(
            TwistStamped,
            '/gobilda/cmd_vel',
            10
        )

	# Set default state to forward
        self.state = 'FORWARD'

	# Initialize variables for later use
        self.back_start_time = None

        self.last_scan_time = self.get_clock().now()

        self.scan_timeout = 3.0


    def send_velocity(self, linear_x, angular_z):
        msg = TwistStamped()

        msg.header.stamp = self.get_clock().now().to_msg()
        msg.twist.linear.x = linear_x
        msg.twist.angular.z = angular_z

        self.cmd_pub.publish(msg)


    def scan_callback(self, msg):
        self.last_scan_time = self.get_clock().now()
        finite_points = []

	# Add finite distances to array for finding nearby objects
        for i, distance in enumerate(msg.ranges):
            if math.isfinite(distance):
                angle = msg.angle_min + i * msg.angle_increment
                finite_points.append((math.degrees(angle), distance))

        self.get_logger().info(
            f'Finite beams: {len(finite_points)}'
        )

        if finite_points:
            closest = min(finite_points, key=lambda point: point[1])

            self.get_logger().info(
                f'Closest object: {closest[1]:.2f} m at {closest[0]:.1f} degrees'
            )

        front_ranges = []
        rear_ranges = []

	# Store angles seperately to differentiate directions
        for i, distance in enumerate(msg.ranges):

            angle = msg.angle_min + i * msg.angle_increment

            if not math.isfinite(distance):
                continue

            if abs(angle) <= math.radians(15):
                front_ranges.append(distance)

            if abs(abs(angle) - math.pi) <= math.radians(15):
                rear_ranges.append(distance)

        front_distance = min(front_ranges) if front_ranges else float('inf')
        rear_distance = min(rear_ranges) if rear_ranges else float('inf')

        self.get_logger().info(
            f'Front: {front_distance:.2f} m | Rear: {rear_distance:.2f} m'
        )

	# forward state with obstacle check
        if self.state == 'FORWARD':

            if front_distance <= 1.0:
                self.get_logger().info(
                    f'Obstacle detected at {front_distance:.2f} m -> BACK'
                )

                self.state = 'BACK'
                self.back_start_time = self.get_clock().now()

                self.send_velocity(-0.2, 0.0)

            else:
                self.send_velocity(0.3, 0.0)

	# backward state with time and obstacle checks
        elif self.state == 'BACK':

            elapsed = (
                self.get_clock().now() - self.back_start_time
            ).nanoseconds / 1e9

            if rear_distance <= 1.0:
                self.get_logger().info('Rear obstacle detected -> TURN')
                self.state = 'TURN'
                self.send_velocity(0.0, 0.3)

            elif elapsed >= 1.0:
                self.get_logger().info('Backed up for 1 second -> TURN')
                self.state = 'TURN'
                self.send_velocity(0.0, 0.3)

            else:
                self.send_velocity(-0.2, 0.0)

	# turn state with distance check
        elif self.state == 'TURN':

            if front_distance >= 4.0:
                self.get_logger().info('Front clear -> FORWARD')
                self.state = 'FORWARD'
                self.send_velocity(0.3, 0.0)

            else:
                self.send_velocity(0.0, 0.3)

        elif self.state == 'STOP':
            self.send_velocity(0.0, 0.0)


def main(args=None):
    rclpy.init(args=args)

    node = BumpAndGo()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.send_velocity(0.0, 0.0)
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()