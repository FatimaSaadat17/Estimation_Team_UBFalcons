#!/usr/bin/env python3
"""Execute third-party OpenCV known-map 2D pose-estimation reference."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ubfalcons.simulator import generate
from ubfalcons.evaluate import metrics,run_estimators
from ubfalcons.opencv_localization import run_opencv_localizer

def main():
    d=generate()
    opencv,corrected=run_opencv_localizer(d)
    out,slam,cone_map,comparison=run_estimators(d)
    gt=d['truth'][['x','y','yaw_rad']].to_numpy()
    result={'benchmark':'OpenCV estimateAffinePartial2D RANSAC geometric localization',
            'easier_scenario_warning':'OpenCV uses the synthetic truth cone map as a pre-mapped reference; EKF-SLAM does not.',
            'opencv_known_map':metrics(opencv,gt),
            'unknown_map_ekf_slam':comparison['ekf_slam'],
            'dead_reckoning':comparison['dead_reckoning'],
            'opencv_successfully_corrected_scans':corrected}
    (ROOT/'results'/'opencv_benchmark.json').write_text(json.dumps(result,indent=2))
    pd.DataFrame({'time_s':d['truth'].time_s,'opencv_x':opencv[:,0],
        'opencv_y':opencv[:,1],'opencv_yaw':opencv[:,2]}).to_csv(ROOT/'results'/'opencv_benchmark.csv',index=False)
    t=d['truth'].time_s.to_numpy()
    fig,ax=plt.subplots(figsize=(10,5.6))
    errors=[('Dead reckoning',np.sqrt((out.dr_x-out.true_x)**2+(out.dr_y-out.true_y)**2),'#d91e2d'),
            ('Unknown-map EKF-SLAM',out.slam_pos_error_m,'#2179a8'),
            ('OpenCV known-map reference',np.linalg.norm(opencv[:,:2]-gt[:,:2],axis=1),'#459d72')]
    for name,values,color in errors:
        ax.plot(t,values,label=name,color=color,lw=2)
    ax.set(xlabel='Time (s)',ylabel='Position error (m)',
           title='THIRD-PARTY REFERENCE / OpenCV known-map geometric localization')
    ax.grid(alpha=.25);ax.legend()
    fig.text(.12,.015,'OpenCV receives a pre-existing reference cone map; EKF-SLAM does not. These are not identical estimation problems.',fontsize=9,color='#666666')
    fig.savefig(ROOT/'results'/'07_opencv_reference_comparison.png',dpi=160,bbox_inches='tight')
    plt.close(fig)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
