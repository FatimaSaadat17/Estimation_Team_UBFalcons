#!/usr/bin/env python3
"""Benchmark against an independently maintained open-source EKF implementation.
Requires pip install -r requirements-optional.txt. Ground-truth map is used ONLY
in this separately marked known-map benchmark, NOT in unknown-map EKF-SLAM.
"""
import sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ubfalcons.simulator import generate
from ubfalcons.evaluate import metrics
from ubfalcons.known_map import run_known_map

def main():
    d=generate()
    own,_=run_known_map(d,backend='native')
    external,_=run_known_map(d,backend='filterpy')
    gt=d['truth'][['x','y','yaw_rad']].to_numpy()
    results={'comparison':'known-map localization; NOT unknown-map SLAM',
             'native_known_map_ekf':metrics(own,gt),
             'filterpy_known_map_ekf':metrics(external,gt),
             'max_position_disagreement_m':float(np.max(np.linalg.norm(own[:,:2]-external[:,:2],axis=1)))}
    (ROOT/'results'/'filterpy_benchmark.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))
if __name__=='__main__':
    main()
