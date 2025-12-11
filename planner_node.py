import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import PoseStamped
import heapq
import math


class AStarPlanner(Node):
    def __init__(self):
        super().__init__("a_star_planner")

        self.costmap = None
        self.goal = None

        self.create_subscription(OccupancyGrid,"/global_costmap/costmap",self.costmap_callback,10)

        self.create_subscription(PoseStamped,"/goal_pose",self.goal_callback,10)

        self.path_pub = self.create_publisher(Path, "/planned_path", 10)

        self.get_logger().info("A* Planner Node Started (Jazzy)")

    
    def costmap_callback(self, msg):
        self.costmap = msg

    
    def goal_callback(self, msg):
        self.goal = msg
        self.get_logger().info("Received goal. Computing path...")
        if self.costmap:
            self.compute_path()

    
    def compute_path(self):
        grid = self.costmap.data
        width = self.costmap.info.width
        height = self.costmap.info.height
        resolution = self.costmap.info.resolution
        origin = self.costmap.info.origin.position

        
        grid2d = [grid[i:i + width] for i in range(0, len(grid), width)]

        
        start_x = int((0 - origin.x) / resolution)
        start_y = int((0 - origin.y) / resolution)

        
        gx = int((self.goal.pose.position.x - origin.x) / resolution)
        gy = int((self.goal.pose.position.y - origin.y) / resolution)

        path = self.a_star(start_x, start_y, gx, gy, grid2d)

        if not path:
            self.get_logger().error("No path found")
            return

        ros_path = Path()
        ros_path.header.frame_id = "map"

        for (x, y) in path:
            pose = PoseStamped()
            pose.header.frame_id = "map"
            pose.pose.position.x = x * resolution + origin.x
            pose.pose.position.y = y * resolution + origin.y
            ros_path.poses.append(pose)

        self.path_pub.publish(ros_path)
        self.get_logger().info("Path published!")

    
    def a_star(self, sx, sy, gx, gy, grid):
        h = lambda x, y: math.sqrt((x - gx)**2 + (y - gy)**2)
        open_list = []
        heapq.heappush(open_list, (0, (sx, sy)))

        came_from = {}
        cost_so_far = {(sx, sy): 0}

        neighbors = [(1,0), (-1,0), (0,1), (0,-1)]

        while open_list:
            _, (x, y) = heapq.heappop(open_list)

            if (x, y) == (gx, gy):
                return self.reconstruct_path(came_from, sx, sy, gx, gy)

            for dx, dy in neighbors:
                nx, ny = x + dx, y + dy

                if nx < 0 or ny < 0 or nx >= len(grid[0]) or ny >= len(grid):
                    continue

                if grid[ny][nx] > 80:  # threshold for obstacle
                    continue

                new_cost = cost_so_far[(x, y)] + 1 + grid[ny][nx] / 100.0

                if (nx, ny) not in cost_so_far or new_cost < cost_so_far[(nx, ny)]:
                    cost_so_far[(nx, ny)] = new_cost
                    priority = new_cost + h(nx, ny)
                    heapq.heappush(open_list, (priority, (nx, ny)))
                    came_from[(nx, ny)] = (x, y)

        return None

    
    def reconstruct_path(self, came_from, sx, sy, gx, gy):
        p = [(gx, gy)]
        while p[-1] != (sx, sy):
            p.append(came_from[p[-1]])
        p.reverse()
        return p



def main(args=None):
    rclpy.init(args=args)
    node = AStarPlanner()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
