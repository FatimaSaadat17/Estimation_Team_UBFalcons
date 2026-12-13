"""Checks that need no ROS 2. Run from the repository root:

    python -m pytest -q weeks/week-03/zayd
"""
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

REPO = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cone_map_ros.core import MapCheck, from_message, gate_midpoints, replay, to_message  # noqa: E402


def fake_map():
    return NS(header=NS(frame_id='', stamp=None), seq=0, cones=[])


def fake_cone():
    return NS(id=0, position=NS(x=0.0, y=0.0, z=0.0), colour='', covariance=[0.0] * 4,
              n_observations=0, last_seen_step=0)


def send(data):
    """Dictionary -> message -> dictionary, with the replay time as the stamp."""
    ns = round(data['header']['stamp'] * 1e9)
    stamp = NS(sec=ns // 10**9, nanosec=ns % 10**9)
    return from_message(to_message(data, stamp, fake_map, fake_cone))


@pytest.fixture(scope='module')
def base():
    return replay(REPO, 'base')


def run_check(maps, expected, delay=0.01):
    check = MapCheck()
    for data in maps:
        received = send(data)
        check.add(received, received['header']['stamp'] + delay)
    return check.finish(expected)


@pytest.mark.parametrize('run', ['base', 'dropout', 'high_noise', 'two_laps'])
def test_final_map_matches_the_exported_file(run):
    exported = json.loads((REPO / 'task2/results' / run / 'map.json').read_text(encoding='utf-8'))
    final = replay(REPO, run)[-1]
    assert [(c['id'], c['colour']) for c in final['cones']] == \
        [(c['id'], c['colour']) for c in exported['cones']]
    for a, b in zip(final['cones'], exported['cones']):
        assert (a['x'], a['y']) == pytest.approx((b['x'], b['y']), abs=1e-3)


def test_message_round_trip_keeps_every_field(base):
    received = send(base[-1])
    assert received['cones'] == base[-1]['cones']
    assert received['header']['stamp'] == pytest.approx(base[-1]['header']['stamp'])
    assert received['header']['seq'] == base[-1]['header']['seq']


@pytest.mark.parametrize('run', ['base', 'high_noise', 'two_laps'])
def test_complete_run_passes(run):
    maps = replay(REPO, run)
    assert run_check(maps, maps[-1]) == []


def test_seq_counts_applied_scans():
    maps = replay(REPO, 'dropout')
    assert [m['header']['seq'] for m in maps] == list(range(1, 146))


def test_old_wrong_and_incomplete_maps_fail(base):
    assert any('old on arrival' in p for p in run_check(base, base[-1], delay=0.6))
    assert any('final seq' in p for p in run_check(base[:-1], base[-1]))
    moved = copy.deepcopy(base)
    moved[-1]['cones'][0]['x'] += 0.01
    assert run_check(moved, base[-1]) == ['final map: cone 0 differs']
    assert any('gap' in p for p in run_check(base[:50] + base[53:], base[-1]))
    assert MapCheck().finish(base[-1]) == ['no map was received']


def test_gates_use_both_colours(base):
    assert len(gate_midpoints(base[-1]['cones'])) == 23
    blue_only = [c for c in base[-1]['cones'] if c['colour'] == 'blue']
    assert gate_midpoints(blue_only) == []
