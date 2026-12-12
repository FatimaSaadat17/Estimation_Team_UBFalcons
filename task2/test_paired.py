import pytest
import numpy as np
import pandas as pd
from export_task1 import DATA, OUT, cases
from estimator import replay, HEADER
from cone_mapping.interfaces import poses_from_dataframe
from task1_motion_validation.validation import simulate


@pytest.mark.parametrize('scenario,seed,case',list(cases()))
def test_fatima_export(scenario,seed,case):
    od,obs,_ = simulate(scenario,seed)
    stored = pd.read_csv(OUT/'poses'/f'{case}.csv')
    expected,log = replay(od,obs,'task1')
    assert stored.columns.tolist()==HEADER and len(stored)==81
    np.testing.assert_allclose(stored,expected,atol=1e-9)
    np.testing.assert_allclose(stored.t,np.arange(81)/10,atol=1e-9)
    assert (stored.yaw.ge(-np.pi)&stored.yaw.lt(np.pi)).all()
    assert set(obs.step)<=set(stored.step)
    for p in poses_from_dataframe(stored).values():
        assert np.linalg.eigvalsh(p.cov).min()>=-1e-10
    np.testing.assert_allclose(log,pd.read_csv(OUT/'audit'/f'{case}.csv'),atol=1e-9)


def test_scan_time_s():
    od,obs,_ = simulate('straight',42)
    with pytest.raises(ValueError,match='Resample'):
        replay(od,obs.assign(time_s=obs.time_s+.01),'task1')


def test_reference_reproduced():
    for name in ['summary.csv','metrics_by_seed.csv']:
        pd.testing.assert_frame_equal(pd.read_csv(DATA.parent/'results'/name),pd.read_csv(OUT/'reference'/name),atol=1e-8,rtol=0)
