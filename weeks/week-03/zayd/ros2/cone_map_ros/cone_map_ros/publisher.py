"""Publish the cone map on /estimation/cone_map by replaying a recorded run at real speed.

Official format: falcons_msgs/ConeMap at 10 Hz, QoS reliable, keep last 5, volatile
(UBFalcons/apc-autonomy, interfaces/ros/falcons_msgs/README.md).
"""
import rclpy
from builtin_interfaces.msg import Time
from falcons_msgs.msg import ConeMap, MapCone
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from .core import RATE_HZ, TOPIC, check_official, replay, to_message, to_official

# The team's QoS for every non-sensor topic. Volatile: a subscriber that joins late waits
# for the next message (at most 0.1 s) instead of being handed an old one.
MAP_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=5,
                     reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.VOLATILE)


class ConeMapPublisher(Node):
    def __init__(self):
        super().__init__('cone_map_publisher')
        repo = self.declare_parameter('repo', '.').value
        run = self.declare_parameter('run', 'base').value
        self.wait = self.declare_parameter('wait_for_subscriber', False).value
        self.maps = [to_official(m) for m in replay(repo, run)]
        bad = [p for m in self.maps for p in check_official(m)]
        if bad:
            raise ValueError(f'the replayed map breaks the official format: {bad[0]}')
        self.next = 0               # first snapshot not yet reached
        self.start_ns = None
        self.pub = self.create_publisher(ConeMap, TOPIC, MAP_QOS)
        self.timer = self.create_timer(1.0 / RATE_HZ, self.tick)
        self.get_logger().info(f'Ready to publish {len(self.maps)} maps from run "{run}" '
                               f'on {TOPIC} at {RATE_HZ:g} Hz')

    def tick(self):
        """Every 0.1 s: send the newest map whose time has come."""
        now = self.get_clock().now().nanoseconds
        if self.start_ns is None:
            if self.wait and self.pub.get_subscription_count() == 0:
                return
            self.start_ns = now
        while self.next < len(self.maps) and \
                self.start_ns + round(self.maps[self.next]['header']['stamp'] * 1e9) <= now:
            self.next += 1
        if self.next == 0:
            return
        data = self.maps[self.next - 1]
        due = self.start_ns + round(data['header']['stamp'] * 1e9)   # the pose time, not "now"
        self.pub.publish(to_message(data, Time(sec=due // 10**9, nanosec=due % 10**9),
                                    ConeMap, MapCone))
        if self.next == len(self.maps):
            self.timer.cancel()     # the recording is over: stop, as a real map would go stale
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
