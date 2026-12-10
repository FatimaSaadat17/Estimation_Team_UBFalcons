"""2D world / car / sensor coordinate transforms. Distances m, angles rad."""
import numpy as np

def wrap(a):
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi

def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])

def local_to_world(point_local, pose):
    """pose=(x_world,y_world,yaw_ccw), local X forward / local Y left."""
    return np.asarray(pose[:2], float) + rotation(pose[2]) @ np.asarray(point_local, float)

def world_to_local(point_world, pose):
    return rotation(pose[2]).T @ (np.asarray(point_world, float) - np.asarray(pose[:2], float))

def sensor_to_world(point_sensor, car_pose, sensor_in_car=(0., 0., 0.)):
    return local_to_world(local_to_world(point_sensor, sensor_in_car), car_pose)

def world_to_sensor(point_world, car_pose, sensor_in_car=(0., 0., 0.)):
    return world_to_local(world_to_local(point_world, car_pose), sensor_in_car)

def cartesian_to_polar(point_xy):
    x, y = point_xy
    return np.array([np.hypot(x, y), np.arctan2(y, x)])

def polar_to_cartesian(r, bearing):
    return np.array([r * np.cos(bearing), r * np.sin(bearing)])
