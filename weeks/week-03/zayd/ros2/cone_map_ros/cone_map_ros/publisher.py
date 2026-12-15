"""Publish the cone map on /estimation/cone_map by replaying a recorded run at real speed."""
import rclpy
from builtin_interfaces.msg import Time
from cone_map_msgs.msg import Cone, ConeMap
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from .core import TOPIC, replay, to_message

# Keep only the newest map, deliver it reliably, and give it to late subscribers too.
MAP_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                     reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)


class ConeMapPublisher(Node):
    def __init__(self):
        super().__init__('cone_map_publisher')
        repo = self.declare_parameter('repo', '.').value
        run = self.declare_parameter('run', 'base').value
        self.wait = self.declare_parameter('wait_for_subscriber', False).value
        self.maps = replay(repo, run)
        self.next = 0
        self.start_ns = None
        self.pub = self.create_publisher(ConeMap, TOPIC, MAP_QOS)
        self.create_timer(0.01, self.tick)
        self.get_logger().info(f'Ready to publish {len(self.maps)} maps from run "{run}" on {TOPIC}')

    def tick(self):
        if self.next >= len(self.maps):
            return                      # finished; stay alive so late subscribers get the last map
        if self.start_ns is None:
            if self.wait and self.pub.get_subscription_count() == 0:
                return
            self.start_ns = self.get_clock().now().nanoseconds
        data = self.maps[self.next]
        due = self.start_ns + round(data['header']['stamp'] * 1e9)
        if self.get_clock().now().nanoseconds < due:
            return
        stamp = Time(sec=due // 10**9, nanosec=due % 10**9)
        self.pub.publish(to_message(data, stamp, ConeMap, Cone))
        self.next += 1
        if self.next == len(self.maps):
            self.get_logger().info('Replay finished')


def main():
    rclpy.init()
    node = None
    try:
        node = ConeMapPublisher()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():
            raise               # a real error
        # Otherwise the process was asked to stop at an awkward moment
        # (while starting or publishing). That is a normal shutdown.
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
