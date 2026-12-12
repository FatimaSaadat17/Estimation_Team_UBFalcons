"""Generate Task 2 posteriors from Fatima's measured channels only."""
from pathlib import Path
import sys
import pandas as pd
from estimator import replay

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from task1_motion_validation.validation import cases

DATA = ROOT/'task1_motion_validation'/'data'
OUT = ROOT/'task2'/'results'/'fatima'


def export(data=DATA, dest=OUT):
    for folder in ('poses','audit'):
        (dest/folder).mkdir(parents=True,exist_ok=True)
    for _,_,case in cases():
        odo = pd.read_csv(data/case/'odom.csv')
        scans = pd.read_csv(data/case/'observations.csv')
        if 'time_s' not in scans:
            raise ValueError(f'{case}: missing scan time_s')
        poses, audit = replay(odo, scans, 'task1')
        poses.to_csv(dest/'poses'/f'{case}.csv',index=False)
        audit.to_csv(dest/'audit'/f'{case}.csv',index=False)


if __name__ == '__main__':
    export()
