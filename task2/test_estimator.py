import json
import pytest
from estimator import *
from ubfalcons.simulator import generate
from ubfalcons.motion import integrate
from cone_mapping.interfaces import poses_from_dataframe

ROOT = Path(__file__).parent/'results'


@pytest.mark.parametrize('name','base high_noise dropout stationary straight turning two_laps'.split())
def test_replay_and_handoff(name):
    folder = ROOT/name
    odo,obs,poses,log = [pd.read_csv(folder/(n+'.csv')) for n in ['odom','detections','poses','audit']]
    p,a = replay(odo,obs,'high_noise' if name=='high_noise' else 'base')
    assert list(p.columns) == 'step,t,x,y,yaw,cov_xx,cov_xy,cov_xyaw,cov_yy,cov_yyaw,cov_yawyaw'.split(',')
    np.testing.assert_allclose(p,poses,atol=1e-9)
    np.testing.assert_allclose(a,log,atol=1e-9)
    assert np.isfinite(p.values).all() and p.yaw.between(-np.pi,np.pi,inclusive='left').all()
    assert set(obs.step)<=set(p.step) and p.step.tolist()==list(range(len(odo)+1))
    np.testing.assert_allclose(p.t,np.r_[0,odo.time_s])
    assert (a.posterior_xy_trace<=a.prior_xy_trace+1e-12).all()
    assert (a.posterior_xy_trace<a.prior_xy_trace-1e-8).any()
    for pose in poses_from_dataframe(p).values():
        assert np.linalg.eigvalsh(pose.cov).min()>=-1e-10
    if name!='two_laps':
        truth = pd.read_csv(folder/'evaluation_only.csv')[['x','y','yaw_rad']].values
        dr = integrate(odo[ODO[2:]].values)
        for e in [lambda x: np.linalg.norm(x[:,:2]-truth[:,:2],axis=1),lambda x: wrap(x[:,2]-truth[:,2])]:
            assert np.linalg.norm(e(p[['x','y','yaw']].values))<np.linalg.norm(e(dr))


@pytest.mark.parametrize('name',['base','high_noise','dropout','two_laps'])
def test_map(name):
    m = json.loads((ROOT/name/'map.json').read_text())
    n = 300 if name=='two_laps' else 150
    assert len(m['cones'])==46 and len({c['id'] for c in m['cones']})==46
    assert m['header']['frame_id']=='map' and m['header']['seq']==n and np.isclose(m['header']['stamp'],n*.2)


def test_without_cones():
    odo = generate()['odom'].iloc[:30]
    p,a = replay(odo,pd.DataFrame(columns=OBS))
    np.testing.assert_allclose(p[['x','y','yaw']],integrate(odo[ODO[2:]].values))
    assert (np.diff(a.posterior_xy_trace)>0).all() and a.updates.sum()==0


def test_truth_independence():
    d = generate()
    od,ob = d['odom'].iloc[:10],d['observations'].query('step<=10')
    np.testing.assert_array_equal(replay(od,ob)[0],replay(od.assign(x=np.nan),ob.assign(cone_id_eval_only='bad',truth=999))[0])


@pytest.mark.parametrize('key,value',[('dt_s',0),('time_s',.3),('step',2),('v_mps',np.nan)])
def test_bad_motion(key,value):
    od = generate()['odom']
    od.loc[0,key] = value
    with pytest.raises(ValueError):
        replay(od,pd.DataFrame(columns=OBS))


@pytest.mark.parametrize('key,value',[('step',999),('range_m',0),('bearing_rad',np.inf),('t',.05)])
def test_bad_scan(key,value):
    d = generate()
    with pytest.raises(ValueError):
        replay(d['odom'],d['observations'].assign(**{key:value}))


def test_wrap_and_update():
    f = Filter()
    f.predict(0,np.pi,1)
    assert np.isclose(f.x[2],-np.pi)
    f.observe([(3,np.pi-1e-5,'blue')])
    f.predict(0,0,.2)
    f.observe([(3,-np.pi+1e-5,'blue')])
    assert f.updates==1 and len(f.colors)==1
    assert np.linalg.eigvalsh(f.P).min()>-1e-10


def test_message_fields():
    from types import SimpleNamespace as Obj
    from ros_pose import message
    def factory():
        return Obj(header=Obj(),pose=Obj(pose=Obj(position=Obj(),orientation=Obj())))
    stamp = Obj(sec=3,nanosec=200000000)
    df = pd.read_csv(ROOT/'base/poses.csv')
    m = message(df.iloc[16],stamp,factory)
    assert m.header.stamp is stamp and m.header.frame_id=='map'
    assert m.pose.pose.position.x==df.iloc[16].x
    q = m.pose.pose.orientation
    assert np.isclose(2*np.arctan2(q.z,q.w),df.iloc[16].yaw)
    np.testing.assert_allclose(np.reshape(m.pose.covariance,(6,6))[np.ix_([0,1,5],[0,1,5])],poses_from_dataframe(df)[16].cov)
