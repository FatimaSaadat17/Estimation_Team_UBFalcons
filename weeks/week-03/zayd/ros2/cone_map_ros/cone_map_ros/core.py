"""Everything that does not need ROS 2, so it can be tested on any laptop.

The map leaves Estimation in the team's official format: falcons_msgs/ConeMap on
/estimation/cone_map (UBFalcons/apc-autonomy, interfaces/ros/falcons_msgs, branch
platform/ros2-loop, 14 Dec 2026). check_official() copies the rules of ConeMap.validate()
and MapCone.validate() in that repo's interfaces/messages.py.
"""
import math
import sys
from pathlib import Path

TOPIC = '/estimation/cone_map'
RATE_HZ = 10.0           # official rate for /estimation/cone_map
TIMEOUT_S = 0.4          # official time-out: an older map counts as missing (TIMEOUTS in messages.py)
CONE_CLASSES = ('blue', 'yellow', 'orange', 'big_orange', 'unknown')   # ConeObservation CLASS_*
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
    """Feed one recorded run to the mapper. Returns one full map (Week 2 contract) per pose.

    The car has a pose every 0.2 s but not always cones in view. A pose with no cones leaves
    the map unchanged, but the map is still current at that time, so it gets a snapshot too.
    Otherwise a 0.4 s gap in the dropout run would make Planning treat the map as missing.
    stamp is the pose time; seq counts the scans applied so far.
    """
    repo = use_repo(repo)
    import pandas as pd
    from cone_mapping import ConeMapper, method_c
    from cone_mapping.interfaces import ConeObservation, map_to_dict, poses_from_dataframe

    folder = repo / 'task2/results' / run
    poses = poses_from_dataframe(pd.read_csv(folder / 'poses.csv'))
    scans = {int(step): scan for step, scan in pd.read_csv(folder / 'detections.csv').groupby('step')}
    config = method_c()
    if run == 'high_noise':      # same sensor settings as task2/validate.py
        config.range_std, config.bearing_std = 0.29, 0.05
    mapper = ConeMapper(config)
    maps, applied = [], 0
    for step in sorted(poses):
        pose = poses[step]
        if step in scans:        # the mapper only runs when there is something to add
            mapper.update(pose, [ConeObservation(float(r.range_m), float(r.bearing_rad), str(r.color))
                                 for r in scans[step].itertuples(index=False)])
            applied += 1
        maps.append(map_to_dict(mapper.confirmed(), pose.t, applied))
    return maps


def to_official(data):
    """Full map (Week 2 contract) -> only the fields of the official ConeMap.

    Left out, because the official message has no field for them: seq, units, and each cone's
    covariance and last_seen_step. They stay in the JSON files. n_observations becomes times_seen.
    """
    return {'header': {'frame_id': data['header']['frame_id'], 'stamp': data['header']['stamp']},
            'cones': [{'id': c['id'], 'x': c['x'], 'y': c['y'], 'colour': c['colour'],
                       'times_seen': c['n_observations']} for c in data['cones']]}


def check_official(data):
    """Return a list of problems with an official map; an empty list means it is valid."""
    problems = []
    stamp = data['header']['stamp']
    if data['header']['frame_id'] != 'map':
        problems.append("frame_id must be 'map'")
    if not isinstance(stamp, (int, float)) or not math.isfinite(stamp) or stamp < 0:
        problems.append(f'stamp must be a time in seconds, 0 or later, got {stamp!r}')
    seen = set()
    for c in data['cones']:
        where = f"cone {c.get('id')!r}"
        if not isinstance(c['id'], int) or c['id'] < 0:
            problems.append(f'{where}: id must be a whole number >= 0')
        elif c['id'] in seen:
            problems.append(f'{where}: duplicate id')
        seen.add(c['id'])
        if not all(isinstance(c[k], (int, float)) and math.isfinite(c[k]) for k in ('x', 'y')):
            problems.append(f'{where}: x and y must be finite numbers')
        if c['colour'] not in CONE_CLASSES:
            problems.append(f"{where}: colour {c['colour']!r} is not one of {CONE_CLASSES}")
        if not isinstance(c['times_seen'], int) or c['times_seen'] < 1:
            problems.append(f'{where}: times_seen must be a whole number >= 1')
    return problems


def to_message(data, stamp, map_type, cone_type):
    """Official map dictionary -> falcons_msgs/ConeMap. stamp is a ROS time message."""
    msg = map_type()
    msg.header.frame_id = data['header']['frame_id']
    msg.header.stamp = stamp
    cones = []
    for c in data['cones']:
        cone = cone_type()
        cone.id = c['id']
        cone.x, cone.y = float(c['x']), float(c['y'])
        cone.colour = c['colour']
        cone.times_seen = c['times_seen']
        cones.append(cone)
    msg.cones = cones
    return msg


def from_message(msg):
    """falcons_msgs/ConeMap -> official map dictionary."""
    stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
    return {'header': {'frame_id': msg.header.frame_id, 'stamp': stamp},
            'cones': [{'id': int(c.id), 'x': float(c.x), 'y': float(c.y), 'colour': c.colour,
                       'times_seen': int(c.times_seen)} for c in msg.cones]}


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
    """Collects received official maps and decides whether the run passed."""

    def __init__(self):
        self.received = 0
        self.last = None
        self.problems = []
        self._last_time = None

    def add(self, data, now):
        """Check one received map. now uses the same clock as the stamp."""
        stamp = data['header']['stamp']
        where = f'map stamped {stamp:.2f} s'
        self.problems += [f'{where}: {p}' for p in check_official(data)]
        if now - stamp > TIMEOUT_S:
            self.problems.append(f'{where}: {now - stamp:.2f} s old on arrival (stale)')
        if self.last and stamp < self.last['header']['stamp']:
            self.problems.append(f'{where}: stamp went backwards')
        if self._last_time is not None and now - self._last_time > TIMEOUT_S:
            self.problems.append(f'{where}: {now - self._last_time:.2f} s gap before it')
        self.received += 1
        self.last, self._last_time = data, now

    def finish(self, expected):
        """Compare the last received map with the expected final map. Returns all problems."""
        if self.last is None:
            return ['no map was received']
        problems = list(self.problems)
        got = {c['id']: c for c in self.last['cones']}
        want = {c['id']: c for c in expected['cones']}
        if got.keys() != want.keys():
            problems.append('final map has different cone ids')
        for i in got.keys() & want.keys():
            if got[i] != want[i]:
                problems.append(f'final map: cone {i} differs')
        if not gate_midpoints(self.last['cones']):
            problems.append('no blue/yellow gate could be built from the final map')
        return problems
