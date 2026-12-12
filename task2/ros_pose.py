"""Offline-tested field adapter. Requires geometry_msgs at runtime for real messages."""
from math import sin,cos
import numpy as np


def message(row, detection_stamp, factory=None):
    if factory is None:
        from geometry_msgs.msg import PoseWithCovarianceStamped
        factory = PoseWithCovarianceStamped
    m = factory()
    m.header.frame_id = 'map'
    m.header.stamp = detection_stamp
    p = m.pose.pose
    p.position.x,p.position.y,p.position.z = float(row.x),float(row.y),0.
    p.orientation.x,p.orientation.y = 0.,0.
    p.orientation.z,p.orientation.w = sin(row.yaw/2),cos(row.yaw/2)
    cov = np.diag([0.,0.,1e6,1e6,1e6,0.])
    cov[np.ix_([0,1,5],[0,1,5])] = [[row.cov_xx,row.cov_xy,row.cov_xyaw],
        [row.cov_xy,row.cov_yy,row.cov_yyaw],[row.cov_xyaw,row.cov_yyaw,row.cov_yawyaw]]
    m.pose.covariance = cov.ravel().tolist()
    return m
