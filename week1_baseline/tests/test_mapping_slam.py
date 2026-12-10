import numpy as np
from ubfalcons.evaluate import (five_cone_demo,association_failure_demo,
                                run_estimators)
from ubfalcons.simulator import generate
from ubfalcons.ekf_slam import EKFSLAM

def test_five_cones_no_duplicate():
    cm,counts,truth=five_cone_demo()
    assert counts==[5,5,5,5]
    assert all(c.count==4 for c in cm.cones)

def test_color_aware_mapping_prevents_false_merge():
    naive,color=association_failure_demo()
    assert len(naive.cones)==1
    assert len(color.cones)==2

def test_ekf_slam_improves_position_vs_odom_on_seeded_fixture():
    d=generate()
    _,est,mapping,results=run_estimators(d)
    assert results['ekf_slam']['position_rmse_m'] < results['dead_reckoning']['position_rmse_m']
    assert results['ekf_slam_map']['mapped_cones']==46
    assert results['slam_updates']>200
    assert np.allclose(est.P,est.P.T,atol=1e-8)
    assert np.linalg.eigvalsh(est.P).min()>-1e-8

def test_truth_and_oracle_ids_not_accessed_during_estimation():
    d=generate()
    out1,slam1,_,_=run_estimators(d)
    changed=dict(d)
    changed['truth']=d['truth'].copy()
    changed['truth']['x'] += 1000.
    changed['observations']=d['observations'].copy()
    changed['observations']['cone_id_eval_only']='REDACTED'
    changed['cones']=d['cones'].copy()
    changed['cones']['x'] += 900.
    out2,slam2,_,_=run_estimators(changed)
    assert np.allclose(out1[['slam_x','slam_y','slam_yaw']].to_numpy(),
                       out2[['slam_x','slam_y','slam_yaw']].to_numpy())
    assert np.allclose(slam1.x,slam2.x)

def test_low_observation_period_predicts_without_truth():
    e=EKFSLAM()
    for _ in range(12):e.predict(2.,.08,.1);e.observe([])
    assert e.n_landmarks==0
    assert np.linalg.norm(e.x[:2])>2.
