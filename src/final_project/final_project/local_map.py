import rclpy
from rclpy.node import Node

# Needed imports
from math import cos, sin, isfinite, floor
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import Pose, Point, Quaternion


class LocalCostmap(Node):
    def __init__(self):
        super().__init__('local_costmap')

        # Map config
        self.map_width = 300            # cells
        self.map_height = 300           # cells
        self.map_resolution = 0.05      # resolution * cells  => 15 m x 15 m map

        # Occupancy conventions
        self.UNKNOWN = -1
        self.FREE = 0
        self.OCCUPIED = 100

        # Incoming LaserScan message
        self.latest_scan = None
        self.scan_sub = self.create_subscription(
            LaserScan,
            '/scan',
            self.laser_callback,
            10
        )

        # Outgoing OccupancyGrid message (we'll fill .info and .header)
        self.publisher_ = self.create_publisher(
            OccupancyGrid,
            '/local_costmap',
            10
        )
        self.publish_map = OccupancyGrid()
        self._init_map_info()

        '''
        nav_msgs/OccupancyGrid.msg

        Header header
        MapMetaData info
        int8[] data
        '''

        # Precompute robot's cell (center of grid)
        self.cx = self.map_width // 2
        self.cy = self.map_height // 2

    ''' Initialize static OccupancyGrid.info and origin so the robot is at the map center. '''
    def _init_map_info(self):
        self.publish_map.info.resolution = self.map_resolution
        self.publish_map.info.width = self.map_width
        self.publish_map.info.height = self.map_height

        # Place (0,0) of the grid so that the robot (base frame origin) is at the center cell.
        # That means the map origin (bottom-left corner in world coords) is shifted negative by half-size.
        origin = Pose()
        origin.position.x = - (self.map_width * self.map_resolution) / 2.0
        origin.position.y = - (self.map_height * self.map_resolution) / 2.0
        origin.position.z = 0.0
        origin.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
        self.publish_map.info.origin = origin

    ''' Meters in robot frame -> map indices (mx, my). Returns None if out of bounds. '''
    # Input: (x, y) coordinates of a point in the Cartesian plane
    # Output: Corresponding cell in the occupancy grid
    def world_to_map(self, x_m, y_m):
        origin = self.publish_map.info.origin.position

        mx = floor((x_m - origin.x) / self.map_resolution)
        my = floor((y_m - origin.y) / self.map_resolution)

        if 0 <= mx < self.map_width and 0 <= my < self.map_height:
            return mx, my
        
        return None

    # Bresenham's Line Algorithm: inclusive endpoints
    # Input: 2-points on the Cartesian plane (i.e. a line)
    # (The first point is the robot origin, while the sencond is a single beam's endpoint)
    # Output: All the cells that that the beam crosses. i.e. the free cells.
    def bresenham_line_algorithm(self, x0, y0, x1, y1):
        '''
        plotLine(x0, y0, x1, y1):
            dx = abs(x1 - x0)
            sx = x0 < x1 ? 1 : -1
            dy = -abs(y1 - y0)
            sy = y0 < y1 ? 1 : -1
            error = dx + dy

            while True:
                plot(x0, y0)
                e2 = 2 * error
                if e2 >= dy:
                    if x0 == x1 break
                    error = error + dy
                    x0 = x0 + sx
                if e2 <= dx:
                    if y0 == y1 break
                    error = error + dx
                    y0 = y0 + sy
        '''
        # Return all cells on the line, including both endpoints.
        cells = []

        dx = abs(x1 - x0)
        step_x = 1 if x0 < x1 else -1
        dy = abs(y1 - y0)
        step_y = 1 if y0 < y1 else -1
        error = dx - dy

        while True:
            cells.append((x0, y0))
            error2 = 2 * error

            if error2 > -dy:
                if x0 == x1: break
                error -= dy
                x0 += step_x

            if error2 < dx:
                if y0 == y1: break
                error += dx
                y0 += step_y

        return cells

    ''' Cache the most recent LaserScan'''
    def laser_callback(self, msg: LaserScan):
        self.latest_scan = msg
        self.build_occupancy_grid()

    # Input: x & y coordinates;
    # Output: list of free cells along the ray (excludes the last cell)
    def raytrace(self, x_cell, y_cell):
        # Compute free cells for a single beam
        # This function should call self.bresenham_line_algorithm
        free_cells = self.bresenham_line_algorithm(self.cx, self.cy, x_cell, y_cell)
        return free_cells[:-1]

    ''' Build and Publish the Occupancy Grid from the most recent LiDAR Scan '''
    def build_occupancy_grid(self):
        # First, check that the scan data is ready
        # Second, iterate through beams to create the map!
        scan = self.latest_scan
        
        if scan is None:
            return
        
        # Start each scan with all cells unknown.
        grid = [self.UNKNOWN] * (self.map_width * self.map_height)

        # Store occupied endpoints separately so free rays from other beams
        # cannot overwrite them.
        occupied_cells = []

        for index, range_value in enumerate(scan.ranges):
            angle = scan.angle_min + index * scan.angle_increment
            dx = cos(angle)
            dy = sin(angle)

            # Positive infinity: assume no obstacle was detected within range.
            if range_value == float('inf'):
                if not isfinite(scan.range_max) or scan.range_max <= 0:
                    continue

                distance = scan.range_max
                obstacle_detected = False

            # NaN, negative infinity, and finite out-of-range values are ignored.
            elif isfinite(range_value):
                if not (scan.range_min <= range_value <= scan.range_max):
                    continue

                distance = range_value
                obstacle_detected = True

            else:
                continue

            # Calculate how far the ray can travel before it leaves the grid.
            # The grid is centered on the LiDAR.
            half_width = self.map_width * self.map_resolution / 2.0
            half_height = self.map_height * self.map_resolution / 2.0

            distance_to_x_edge = half_width / abs(dx) if abs(dx) > 1e-12 else float('inf')
            distance_to_y_edge = half_height / abs(dy) if abs(dy) > 1e-12 else float('inf')

            boundary_distance = min(distance_to_x_edge, distance_to_y_edge)

            # A finite hit counts as an obstacle only if it lies inside the grid.
            hit_inside_grid = obstacle_detected and distance < boundary_distance

            if distance >= boundary_distance:
                # Stop a tiny distance inside the boundary so world_to_map()
                # returns a valid cell rather than an out-of-bounds index.
                distance = boundary_distance - 1e-6

            x_m = distance * dx
            y_m = distance * dy
            endpoint = self.world_to_map(x_m, y_m)

            if endpoint is None:
                continue

            x_cell, y_cell = endpoint

            # This returns both endpoints, including the clipped endpoint.
            cells = self.bresenham_line_algorithm(
                self.cx, self.cy, x_cell, y_cell
            )

            if hit_inside_grid:
                # The final cell contains the detected obstacle.
                free_cells = cells[:-1]
                occupied_cells.append((x_cell, y_cell))
            else:
                # No obstacle inside the grid: the final cell is free too.
                free_cells = cells

            for x, y in free_cells:
                grid[y * self.map_width + x] = self.FREE

        for x, y in occupied_cells:
            grid[y * self.map_width + x] = self.OCCUPIED

        # Populate OccupancyGrid message
        self.publish_map.header.stamp = scan.header.stamp

        # Set frame to match your robot frame that LaserScan is in (commonly "base_link" or "laser")
        # The simulation and hardware will have different names for this frame
        self.publish_map.header.frame_id = scan.header.frame_id
        self.publish_map.data = grid

        # Publish
        self.publisher_.publish(self.publish_map)


def main(args=None):
    rclpy.init(args=args)
    
    # Node creation and spin
    local_costmap = LocalCostmap()
    rclpy.spin(local_costmap)
    
    # Node cleanup
    local_costmap.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()