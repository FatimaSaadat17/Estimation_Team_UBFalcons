import numpy as np
import pytest
from ubfalcons.frames import (world_to_local,local_to_world,sensor_to_world,
                             world_to_sensor,wrap)
from ubfalcons.motion import step,integrate

def test_forward_translation():
    assert np.allclose(local_to_world([3,0],[10,0,0]),[13,0])

def test_rotate_ninety_degrees():
    assert np.allclose(local_to_world([3,0],[0,0,np.pi/2]),[0,3],atol=1e-10)

def test_transform_round_trip():
    p=np.array([4.2,-3.5,1.9]);world=np.array([12.,-8.])
    assert np.allclose(local_to_world(world_to_local(world,p),p),world)

def test_sensor_mount_rotation_translation_round_trip():
    p=[10.,3.,.43];mount=[.5,.2,np.pi/8];point=[3.,-.2]
    world=sensor_to_world(point,p,mount)
    assert np.allclose(world_to_sensor(world,p,mount),point,atol=1e-10)

def test_stationary():
    assert np.allclose(step([2,3,.5],0,0,.2),[2,3,.5])

def test_straight():
    assert np.allclose(step([0,0,0],2,0,1),[2,0,0])

def test_constant_turn_quarter_circle():
    a=step([0.,0.,0.],2.,np.pi/2,1.)
    assert np.allclose(a,[4/np.pi,4/np.pi,np.pi/2])

def test_full_circle():
    a=integrate([(2.,np.pi/2,.05)]*80)
    assert np.linalg.norm(a[-1,:2])<1e-10
    assert abs(float(wrap(a[-1,2])))<1e-10

def test_bad_dt():
    with pytest.raises(ValueError):step([0,0,0],1,0,0)
