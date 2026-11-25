import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray
import numpy as np

class WallFollowerVisualizerNode(Node):
    def __init__(self):
        super().__init__('wall_follower_visualizer_node')
        
        # Subscriptions & Publishers
        self.scan_sub = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/foxglove_markers', 10)
        
        self.get_logger().info("Wall Follower & Foxglove Visualizer Node Initialized.")

    def scan_callback(self, msg: LaserScan):
        # 1. Parse LaserScan polar to Cartesian coordinates
        angles = np.arange(msg.angle_min, msg.angle_max + msg.angle_increment/2, msg.angle_increment)
        ranges = np.array(msg.ranges)
                
        # Filter invalid ranges
        valid_idx = (ranges >= msg.range_min) & (ranges <= msg.range_max) & ~np.isnan(ranges) & ~np.isinf(ranges)
        r_valid = ranges[valid_idx]
        th_valid = angles[valid_idx]
        
        x = r_valid * np.cos(th_valid)
        y = r_valid * np.sin(th_valid)
 
        # TODO: Implement your custom RANSAC or Split-and-Merge algorithm here to extract line segments
        model, inlier_mask = self.ransac_line_fitting(x, y)

        # 2. Publish Visualization Markers for Foxglove Studio
        if model is not None:
            self.publish_markers(msg, x, y, inlier_mask)
    
    def ransac_line_fitting(self, x, y, max_iters=100, threshold=0.05):
        n = len(x)
        if n < 2:
            return None, None

        best_model = None
        best_inlier_mask = None
        max_inliers = 0

        for _ in range(max_iters):
            i, j = np.random.choice(n, 2, replace=False)
            x1, y1, x2, y2 = x[i], y[i], x[j], y[j]

            a = y1 - y2
            b = x2 - x1
            norm = np.hypot(a, b)

            if norm < 1e-8:
                continue

            a /= norm
            b /= norm
            c = -(a * x1 + b * y1)

            distances = np.abs(a * x + b * y + c)
            inlier_mask = distances < threshold
            inlier_count = np.sum(inlier_mask)

            if inlier_count > max_inliers:
                max_inliers = inlier_count
                best_model = (a, b, c)
                best_inlier_mask = inlier_mask

        return best_model, best_inlier_mask

    # def publish_markers(self, x_pts, y_pts):
    #     marker_array = MarkerArray()
        
    #     # Example Marker: Render extracted point cloud or line segments
    #     points_marker = Marker()
    #     points_marker.header.frame_id = "laser_frame"
    #     points_marker.header.stamp = self.get_clock().now().to_msg()
    #     points_marker.ns = "lidar_points"
    #     points_marker.id = 0
    #     points_marker.type = Marker.POINTS
    #     points_marker.action = Marker.ADD
        
    #     # Scale for Foxglove point display
    #     points_marker.scale.x = 0.03
    #     points_marker.scale.y = 0.03
        
    #     # Color (Green points)
    #     points_marker.color.r = 0.0
    #     points_marker.color.g = 1.0
    #     points_marker.color.b = 0.0
    #     points_marker.color.a = 1.0
        
    #     for px, py in zip(x_pts, y_pts):
    #         from geometry_msgs.msg import Point
    #         p = Point()
    #         p.x = float(px)
    #         p.y = float(py)
    #         p.z = 0.0
    #         points_marker.points.append(p)
            
    #     marker_array.markers.append(points_marker)
    #     self.marker_pub.publish(marker_array)

    def publish_markers(self, scan_msg, x_pts, y_pts, inlier_mask):
        marker_array = MarkerArray()

        points_marker = Marker()
        points_marker.header.frame_id = scan_msg.header.frame_id
        points_marker.header.stamp = scan_msg.header.stamp
        points_marker.ns = "lidar_points"
        points_marker.id = 0
        points_marker.type = Marker.POINTS
        points_marker.action = Marker.ADD
        points_marker.scale.x = 0.03
        points_marker.scale.y = 0.03
        points_marker.color.g = 1.0
        points_marker.color.a = 1.0

        for px, py in zip(x_pts, y_pts):
            points_marker.points.append(
                Point(x=float(px), y=float(py), z=0.0)
            )

        marker_array.markers.append(points_marker)

        # Red line through the RANSAC inliers
        if inlier_mask is not None and np.any(inlier_mask):
            x_in = x_pts[inlier_mask]
            y_in = y_pts[inlier_mask]

            # Direction along the fitted wall
            direction = np.array([-1.0, 0.0])
            if len(x_in) >= 2:
                centered = np.column_stack((x_in, y_in))
                _, _, vh = np.linalg.svd(centered - centered.mean(axis=0))
                direction = vh[0]

            center = np.array([np.mean(x_in), np.mean(y_in)])
            projections = (np.column_stack((x_in, y_in)) - center) @ direction

            start = center + projections.min() * direction
            end = center + projections.max() * direction

            line_marker = Marker()
            line_marker.header.frame_id = scan_msg.header.frame_id
            line_marker.header.stamp = scan_msg.header.stamp
            line_marker.ns = "ransac_wall"
            line_marker.id = 1
            line_marker.type = Marker.LINE_STRIP
            line_marker.action = Marker.ADD
            line_marker.scale.x = 0.05
            line_marker.color.r = 1.0
            line_marker.color.a = 1.0

            line_marker.points = [
                Point(x=float(start[0]), y=float(start[1]), z=0.0),
                Point(x=float(end[0]), y=float(end[1]), z=0.0),
            ]

            marker_array.markers.append(line_marker)

        self.marker_pub.publish(marker_array)

def main(args=None):
    rclpy.init(args=args)
    node = WallFollowerVisualizerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()