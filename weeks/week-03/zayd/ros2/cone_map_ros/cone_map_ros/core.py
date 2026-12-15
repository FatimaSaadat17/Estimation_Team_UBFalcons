"""Everything that does not need ROS 2, so it can be tested on any laptop."""
import math
import sys
from pathlib import Path

TOPIC = '/estimation/cone_map'
MAX_AGE_S = 0.5          # Simulation's draft interface: an older map counts as missing
MAX_PAIR_M = 6.0         # widest blue/yellow pair treated as one gate


def use_repo(repo):
    """Make Moazzam's mapper and the Week 2 map checker importable."""
    repo = Path(repo).resolve()
    for folder in ('task3_cone_association', 'weeks/week-02/zayd'):
        if not (repo / folder).is_dir():
            raise FileNotFoundError(f'{repo} is not the team repository: {folder} is missing')
        if str(repo / folder) not in sys.path:
            sys.path.insert(0, str(repo / folder))
    return repo


def replay(repo, run):
    """Feed one recorded run to the mapper. Returns the map after each applied scan.

    stamp is the pose time of that scan and seq counts applied scans, as
    map_contract.md proposes. (The JSON exporter does not do this yet.)
    """
    repo = use_repo(repo)
    import pandas as pd
    from cone_mapping import ConeMapper, method_c
    from cone_mapping.interfaces import ConeObservation, map_to_dict, poses_from_dataframe

    folder = repo / 'task2/results' / run
    poses = poses_from_dataframe(pd.read_csv(folder / 'poses.csv'))
    config = method_c()
    if run == 'high_noise':      # same sensor settings as task2/validate.py
        config.range_std, config.bearing_std = 0.29, 0.05
    mapper = ConeMapper(config)
    maps = []
    for step, scan in pd.read_csv(folder / 'detections.csv').groupby('step'):
        if int(step) not in poses:
            continue
        pose = poses[int(step)]
        mapper.update(pose, [ConeObservation(float(r.range_m), float(r.bearing_rad), str(r.color))
                             for r in scan.itertuples(index=False)])
        maps.append(map_to_dict(mapper.confirmed(), pose.t, len(maps) + 1))
    return maps


def to_message(data, stamp, map_type, cone_type):
    """Map dictionary -> ConeMap message. stamp is a ROS time message."""
    msg = map_type()
    msg.header.frame_id = data['header']['frame_id']
    msg.header.stamp = stamp
    msg.seq = data['header']['seq']
    cones = []
    for c in data['cones']:
        cone = cone_type()
        cone.id = c['id']
        cone.position.x, cone.position.y, cone.position.z = c['x'], c['y'], 0.0
        cone.colour = c['colour']
        cone.covariance = c['covariance']
        cone.n_observations = c['n_observations']
        cone.last_seen_step = c['last_seen_step']
        cones.append(cone)
    msg.cones = cones
    return msg


def from_message(msg):
    """ConeMap message -> the same dictionary format as the JSON maps."""
    stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
    return {
        'header': {'frame_id': msg.header.frame_id, 'stamp': stamp, 'seq': int(msg.seq),
                   'units': {'position': 'm', 'covariance': 'm^2'}},
        'cones': [{'id': int(c.id), 'x': float(c.position.x), 'y': float(c.position.y),
                   'colour': c.colour, 'covariance': [float(v) for v in c.covariance],
                   'n_observations': int(c.n_observations),
                   'last_seen_step': int(c.last_seen_step)} for c in msg.cones],
    }


def gate_midpoints(cones):
    """A minimal use of the map: the middle of each blue/yellow cone pair.

    This only shows that the map can be used. It is not Planning's algorithm.
    """
    yellow = [c for c in cones if c['colour'] == 'yellow']
    points = []
    for b in (c for c in cones if c['colour'] == 'blue'):
        if not yellow:
            break
        y = min(yellow, key=lambda c: math.hypot(c['x'] - b['x'], c['y'] - b['y']))
        if math.hypot(y['x'] - b['x'], y['y'] - b['y']) <= MAX_PAIR_M:
            points.append(((b['x'] + y['x']) / 2, (b['y'] + y['y']) / 2))
    return points


class MapCheck:
    """Collects received maps and decides whether the run passed. Needs use_repo() first."""

    def __init__(self):
        self.received = 0
        self.last = None
        self.problems = []
        self._last_time = None

    def add(self, data, now):
        """Check one received map. now uses the same clock as the stamp."""
        from check_map import check_map
        seq = data['header']['seq']
        self.problems += [f'map {seq}: {p}' for p in check_map(data)]
        age = now - data['header']['stamp']
        if age > MAX_AGE_S:
            self.problems.append(f'map {seq}: {age:.2f} s old on arrival')
        if self.last and seq <= self.last['header']['seq']:
            self.problems.append(f'map {seq}: seq did not increase')
        if self._last_time is not None and now - self._last_time > MAX_AGE_S:
            self.problems.append(f'map {seq}: {now - self._last_time:.2f} s gap before it')
        self.received += 1
        self.last, self._last_time = data, now

    def finish(self, expected):
        """Compare the last received map with the expected one. Returns all problems."""
        if self.last is None:
            return ['no map was received']
        problems = list(self.problems)
        got = {c['id']: c for c in self.last['cones']}
        want = {c['id']: c for c in expected['cones']}
        if self.last['header']['seq'] != expected['header']['seq']:
            problems.append(f"final seq is {self.last['header']['seq']}, "
                            f"expected {expected['header']['seq']}")
        if got.keys() != want.keys():
            problems.append('final map has different cone ids')
        for i in got.keys() & want.keys():
            if got[i] != want[i]:
                problems.append(f'final map: cone {i} differs')
        if not gate_midpoints(self.last['cones']):
            problems.append('no blue/yellow gate could be built from the final map')
        return problems
