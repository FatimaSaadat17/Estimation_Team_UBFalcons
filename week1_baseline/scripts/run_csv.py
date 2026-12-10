#!/usr/bin/env python3
"""Process a recorded simulator CSV set without ever injecting truth into estimation."""
import argparse,json,sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ubfalcons.motion import integrate
from ubfalcons.ekf_slam import EKFSLAM
from ubfalcons.evaluate import metrics

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--odom',type=Path,required=True)
    p.add_argument('--observations',type=Path,required=True)
    p.add_argument('--truth',type=Path,help='Optional evaluation only; never passed to estimator')
    p.add_argument('--out',type=Path,default=ROOT/'results'/'recorded_estimates.csv')
    a=p.parse_args()
    od=pd.read_csv(a.odom)
    obs=pd.read_csv(a.observations)
    for col in ('step','v_mps','yaw_rate_rps','dt_s'):
        if col not in od: p.error(f'odom missing {col}')
    for col in ('step','range_m','bearing_rad','color'):
        if col not in obs: p.error(f'observations missing {col}')
    by_step={int(k):list(v[['range_m','bearing_rad','color']].itertuples(index=False,name=None))
             for k,v in obs.groupby('step')}
    controls=od[['v_mps','yaw_rate_rps','dt_s']].to_numpy()
    if not (od.step.to_numpy()==range(1,len(od)+1)).all():
        p.error('odom step must be 1..N, with contiguous samples')
    dead=integrate(controls)
    est=EKFSLAM()
    out=[est.x[:3].copy()]
    for i,(v,w,dt) in enumerate(controls,1):
        est.predict(v,w,dt)
        est.observe(by_step.get(i,[]))
        out.append(est.x[:3].copy())
    data=pd.DataFrame(out,columns=['slam_x','slam_y','slam_yaw'])
    for j,col in enumerate(['dr_x','dr_y','dr_yaw']):
        data[col]=dead[:,j]
    data.insert(0,'step',range(len(data)))
    data.to_csv(a.out,index=False)
    (a.out.parent/(a.out.stem+'_cones.csv')).write_text('x,y,color\n'+'\n'.join(f'{x},{y},{c}' for x,y,c in est.landmarks())+'\n')
    print(f'Wrote {a.out}; inferred {est.n_landmarks} landmarks without truth.')
    if a.truth:
        truth=pd.read_csv(a.truth)
        for col in ('x','y','yaw_rad'):
            if col not in truth: p.error(f'truth missing {col}')
        gt=truth[['x','y','yaw_rad']].to_numpy()
        if len(gt)!=len(data): p.error('truth and odom lengths differ')
        print(json.dumps({'dead_reckoning':metrics(dead,gt),'ekf_slam':metrics(out,gt)},indent=2))
if __name__=='__main__':main()
