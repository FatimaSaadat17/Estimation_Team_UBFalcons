"""Checks that need no ROS 2. Run from the repository root:

    python -m pytest -q weeks/week-03/zayd

Two checks also compare against the official falcons_msgs files. They run when APC_REPO points
to a clone of UBFalcons/apc-autonomy (branch platform/ros2-loop) and are skipped otherwise.
"""
import copy
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

REPO = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cone_map_ros.core import (CONE_CLASSES, RATE_HZ, TIMEOUT_S, MapCheck,  # noqa: E402
                               check_official, from_message, gate_midpoints, replay,
                               to_message, to_official)

RUNS = ['base', 'dropout', 'high_noise', 'two_laps']
APC = Path(os.environ['APC_REPO']) if os.environ.get('APC_REPO') else None
needs_apc = pytest.mark.skipif(APC is None, reason='set APC_REPO to a clone of apc-autonomy')

# Stand-ins for falcons_msgs/ConeMap and MapCone, with exactly the official field names.
MAP_FIELDS = {'header', 'cones'}
CONE_FIELDS = {'id', 'x', 'y', 'colour', 'times_seen'}


def fake_map():
    return NS(header=NS(frame_id='', stamp=None), cones=[])


def fake_cone():
    return NS(id=0, x=0.0, y=0.0, colour='', times_seen=0)


def send(data, at=None):
    """Official dictionary -> message -> dictionary. at: stamp to put on it (default: its own)."""
    ns = round((data['header']['stamp'] if at is None else at) * 1e9)
    return from_message(to_message(data, NS(sec=ns // 10**9, nanosec=ns % 10**9),
                                   fake_map, fake_cone))


def publish_like_the_node(maps, delay=0.01):
    """What Planning receives: every 0.1 s the newest map whose time has come, as publisher.py does.

    Returns (received map, arrival time) pairs.
    """
    out, nxt, k = [], 0, 0
    while True:
        now = k / RATE_HZ
        while nxt < len(maps) and maps[nxt]['header']['stamp'] <= now + 1e-9:
            nxt += 1
        if nxt:
            out.append((send(maps[nxt - 1]), now + delay))
        if nxt == len(maps):
            return out
        k += 1


def run_check(received, expected):
    check = MapCheck()
    for data, now in received:
        check.add(data, now)
    return check.finish(expected)


@pytest.fixture(scope='module')
def maps():
    return {run: replay(REPO, run) for run in RUNS}


@pytest.mark.parametrize('run', RUNS)
def test_final_map_matches_the_exported_file(maps, run):
    exported = json.loads((REPO / 'task2/results' / run / 'map.json').read_text(encoding='utf-8'))
    final = maps[run][-1]
    assert [(c['id'], c['colour']) for c in final['cones']] == \
        [(c['id'], c['colour']) for c in exported['cones']]
    for a, b in zip(final['cones'], exported['cones']):
        assert (a['x'], a['y']) == pytest.approx((b['x'], b['y']), abs=1e-3)


@pytest.mark.parametrize('run', RUNS)
def test_one_map_per_pose_so_no_gap_reaches_the_time_out(maps, run):
    stamps = [m['header']['stamp'] for m in maps[run]]
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    assert len(stamps) == (301 if run == 'two_laps' else 151)
    assert max(gaps) == pytest.approx(0.2, abs=1e-6) and max(gaps) < TIMEOUT_S


def test_poses_without_cones_leave_the_map_unchanged(maps):
    dropout = maps['dropout']
    seqs = [m['header']['seq'] for m in dropout]
    assert seqs[-1] == 145                       # 145 scans applied, as before
    unchanged = [i for i in range(1, len(dropout)) if seqs[i] == seqs[i - 1]]
    assert unchanged                             # the dropout really has poses with no cones
    for i in unchanged:
        assert dropout[i]['cones'] == dropout[i - 1]['cones']


@pytest.mark.parametrize('run', RUNS)
def test_every_map_is_valid_in_the_official_format(maps, run):
    for m in maps[run]:
        official = to_official(m)
        assert set(official) == MAP_FIELDS
        assert all(set(c) == CONE_FIELDS for c in official['cones'])
        assert check_official(official) == []


def test_times_seen_is_the_number_of_sightings(maps):
    final = maps['base'][-1]
    official = to_official(final)
    assert [c['times_seen'] for c in official['cones']] == \
        [c['n_observations'] for c in final['cones']]


def test_message_round_trip_keeps_every_field(maps):
    official = to_official(maps['base'][-1])
    received = send(official)
    assert received['cones'] == official['cones']
    assert received['header']['stamp'] == pytest.approx(official['header']['stamp'])


@pytest.mark.parametrize('run', RUNS)
def test_complete_run_passes_at_10_hz(maps, run):
    official = [to_official(m) for m in maps[run]]
    received = publish_like_the_node(official)
    assert len(received) >= len(official)        # 10 Hz from 5 Hz poses: each map sent about twice
    assert run_check(received, official[-1]) == []


def test_old_wrong_and_incomplete_maps_fail(maps):
    official = [to_official(m) for m in maps['base']]
    good = publish_like_the_node(official)
    late = [(d, t + TIMEOUT_S) for d, t in good]
    assert any('stale' in p for p in run_check(late, official[-1]))
    assert any('different cone ids' in p for p in run_check(good[:40], official[-1]))
    moved = copy.deepcopy(good)
    moved[-1][0]['cones'][0]['x'] += 0.01
    assert run_check(moved, official[-1]) == ['final map: cone 0 differs']
    assert any('gap' in p for p in run_check(good[:50] + good[56:], official[-1]))
    backwards = good[:50] + [good[10]] + good[50:]
    assert any('backwards' in p for p in run_check(backwards, official[-1]))
    assert MapCheck().finish(official[-1]) == ['no map was received']


def test_official_check_catches_bad_fields(maps):
    good = to_official(maps['base'][-1])
    for change, expected in [(lambda m: m['header'].update(frame_id='odom'), 'frame_id'),
                             (lambda m: m['cones'][0].update(colour='red'), 'colour'),
                             (lambda m: m['cones'][0].update(times_seen=0), 'times_seen'),
                             (lambda m: m['cones'][1].update(id=m['cones'][0]['id']), 'duplicate'),
                             (lambda m: m['cones'][0].update(x=float('nan')), 'finite')]:
        bad = copy.deepcopy(good)
        change(bad)
        assert any(expected in p for p in check_official(bad)), expected


def test_gates_use_both_colours(maps):
    cones = to_official(maps['base'][-1])['cones']
    assert len(gate_midpoints(cones)) == 23
    assert gate_midpoints([c for c in cones if c['colour'] == 'blue']) == []


def msg_fields(name):
    """Field names in an official .msg file (constants such as CLASS_BLUE=blue left out)."""
    text = (APC / 'interfaces/ros/falcons_msgs/msg' / f'{name}.msg').read_text(encoding='utf-8')
    return {m.group(1) for m in re.finditer(r'^\s*[\w/\[\]]+\s+(\w+)\s*(?:#.*)?$', text, re.M)}


@needs_apc
def test_fields_match_the_official_msg_files():
    assert msg_fields('ConeMap') == MAP_FIELDS
    assert msg_fields('MapCone') == CONE_FIELDS
    text = (APC / 'interfaces/ros/falcons_msgs/msg/ConeObservation.msg').read_text(encoding='utf-8')
    assert set(re.findall(r'^string CLASS_\w+=(\w+)', text, re.M)) == set(CONE_CLASSES)


@needs_apc
def test_platform_validator_accepts_the_maps(maps):
    sys.path.insert(0, str(APC / 'interfaces'))
    import messages
    assert messages.TIMEOUTS['/estimation/cone_map'] == TIMEOUT_S
    for run in RUNS:
        for m in maps[run]:
            o = to_official(m)
            messages.ConeMap(stamp=o['header']['stamp'], frame=o['header']['frame_id'],
                             cones=[messages.MapCone(**c) for c in o['cones']]).validate()
