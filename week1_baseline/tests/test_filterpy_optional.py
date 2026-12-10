import numpy as np
import pytest
from ubfalcons.simulator import generate
from ubfalcons.known_map import run_known_map

def test_open_source_filterpy_agrees_with_native_model():
    pytest.importorskip('filterpy')
    d=generate()
    native,_=run_known_map(d,backend='native')
    library,_=run_known_map(d,backend='filterpy')
    assert np.max(np.linalg.norm(native[:,:2]-library[:,:2],axis=1)) < 1e-3
