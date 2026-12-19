"""Stand-in for Planning: receive the map, check it, and build gate midpoints from it.

Prints PASS or FAIL and exits with 0 or 1. It does not replace a test with Planning's own code.
"""
import sys

import rclpy
from falcons_msgs.msg import ConeMap
from rclpy.node import Node

from .core import TOPIC, MapCheck, from_message, gate_midpoints, replay, to_official
from .publisher import MAP_QOS

START_TIMEOUT_S = 20.0   # give up if nothing arrives
QUIET_S = 2.0            # the run is over when no map arrives for this long


class PlanningStandIn(Node):
    def __init__(self):
        super().__init__('planning_stand_in')
        repo = self.declare_parameter('repo', '.').value
        run = self.declare_parameter('run', 'base').value
        self.expected = to_official(replay(repo, run)[-1])
        self.check = MapCheck()
        self.last_event = self.now()
        self.create_subscription(ConeMap, TOPIC, self.on_map, MAP_QOS)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_map(self, msg):
        self.last_event = self.now()
        data = from_message(msg)
        self.check.add(data, self.last_event)
        if self.check.received % 50 == 0:
            self.get_logger().info(f"map {self.check.received}: {len(data['cones'])} cones, "
                                   f"{len(gate_midpoints(data['cones']))} gates")

    def finished(self):
        limit = QUIET_S if self.check.received else START_TIMEOUT_S
        return self.now() - self.last_event > limit


def main():
    rclpy.init()
    node = PlanningStandIn()
    try:
        while rclpy.ok() and not node.finished():
            rclpy.spin_once(node, timeout_sec=0.1)
        problems = node.check.finish(node.expected)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    for p in problems:
        print(f'  - {p}')
    print(f"{'FAIL' if problems else 'PASS'}: received {node.check.received} maps, "
          f"final map {len(node.expected['cones'])} cones")
    sys.exit(bool(problems))
