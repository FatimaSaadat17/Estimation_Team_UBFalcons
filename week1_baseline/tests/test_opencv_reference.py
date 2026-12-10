import numpy as np
import pytest
from ubfalcons.simulator import generate
from ubfalcons.opencv_localization import run_opencv_localizer
from ubfalcons.evaluate import metrics

def test_third_party_opencv_geometric_localization_benchmark():
    pytest.importorskip('cv2')
    ds=generate()
    poses,accepted=run_opencv_localizer(ds)
    result=metrics(poses,ds['truth'][['x','y','yaw_rad']].to_numpy())
    assert accepted>100
    assert result['position_rmse_m']<0.5
