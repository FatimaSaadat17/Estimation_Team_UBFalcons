#!/usr/bin/env python3
"""Run all four Week 1 tasks, EKF-SLAM, stress experiments and export figures."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from ubfalcons.simulator import generate
from ubfalcons.evaluate import run_estimators,five_cone_demo,association_failure_demo,metrics
from ubfalcons.known_map import run_known_map
from ubfalcons.frames import local_to_world

FIG=ROOT/'results'
FIG.mkdir(parents=True,exist_ok=True)
COLORS={'blue':'#1476bd','yellow':'#e2ad14'}
RED='#da1828'; INK='#182238'; CYAN='#1c7faa'; GREY='#808b9b'
plt.rcParams.update({'font.family':'DejaVu Sans','figure.facecolor':'white','axes.facecolor':'#fbfcfe',
    'axes.spines.top':False,'axes.spines.right':False,'grid.alpha':.24,
    'axes.titleweight':'bold','axes.labelcolor':INK,'axes.titlesize':14,'font.size':10,
    'savefig.dpi':155})

def save(fig,name):
    fig.savefig(FIG/name,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def fig_frames():
    p=np.array([6.,4.,np.pi/6]); point=np.array([4.,1.]); w=local_to_world(point,p)
    fig,ax=plt.subplots(figsize=(9.2,5.4)); ax.set_title('TASK 1  /  WORLD ↔ VEHICLE COORDINATE FRAMES',loc='left',pad=18)
    ax.scatter([p[0]],[p[1]],s=160,marker='s',c=INK,label='Vehicle origin')
    ax.scatter([w[0]],[w[1]],s=130,marker='^',c=RED,label='Cone')
    for name,angle,color in [('X forward',p[2],CYAN),('Y left',p[2]+np.pi/2,RED)]:
        d=np.array([np.cos(angle),np.sin(angle)])*2.8
        ax.annotate('',xy=p[:2]+d,xytext=p[:2],arrowprops=dict(arrowstyle='->',lw=3,color=color))
        ax.text(*(p[:2]+d*1.08),name,color=color,weight='bold')
    ax.annotate('',xy=w,xytext=p[:2],arrowprops=dict(arrowstyle='->',lw=1.5,linestyle='--',color=GREY))
    ax.text(w[0]+.2,w[1]+.4,f'cone local (4, 1) m\nworld ({w[0]:.2f}, {w[1]:.2f}) m',color=INK)
    ax.axhline(0,c=GREY,lw=.75);ax.axvline(0,c=GREY,lw=.75)
    ax.set(xlim=(-1,13),ylim=(-1,11),xlabel='World X (m)',ylabel='World Y (m)');ax.set_aspect('equal');ax.grid()
    save(fig,'01_coordinate_frames.png')

def scatter_cones(ax,cones,s=17,alpha=.8):
    for color,c in cones.groupby('color'):
        ax.scatter(c.x,c.y,s=s,c=COLORS.get(color,GREY),alpha=alpha,
                   edgecolor=INK,linewidths=.2,label=f'{color.title()} cones')

def fig_trajectory(d,df,known):
    fig,ax=plt.subplots(figsize=(10.5,7.2));ax.set_title('TASK 2 + OPEN CHALLENGE  /  TRAJECTORY RECONSTRUCTION',loc='left',pad=17)
    scatter_cones(ax,d['cones'],s=24,alpha=.7)
    ax.plot(df.true_x,df.true_y,c=INK,lw=3,label='Synthetic truth')
    ax.plot(df.dr_x,df.dr_y,c=RED,lw=2,ls='--',label='Dead reckoning')
    ax.plot(df.slam_x,df.slam_y,c=CYAN,lw=2.2,label='From-scratch EKF-SLAM')
    ax.plot(known[:,0],known[:,1],c='#4a9b72',lw=1.5,ls=':',label='Known-map EKF (oracle map)')
    ax.scatter([df.true_x.iloc[0]],[df.true_y.iloc[0]],s=130,c=INK,marker='*',zorder=8)
    ax.set(xlabel='World X (m)',ylabel='World Y (m)');ax.grid();ax.set_aspect('equal','box');ax.legend(ncol=2,loc='best',framealpha=.95)
    save(fig,'02_trajectory_comparison.png')

def fig_error(df):
    fig,(a,b)=plt.subplots(2,1,figsize=(10,7.5),sharex=True)
    a.set_title('TASK 4  /  ERROR OVER TIME',loc='left',pad=17)
    for ax,prefix,ylabel in [(a,'pos_error_m','Position error (m)'),(b,'heading_error_deg','Absolute heading error (degrees)')]:
        ax.plot(df.time_s,df['dr_'+prefix],c=RED,lw=2,label='Dead reckoning')
        ax.plot(df.time_s,df['slam_'+prefix],c=CYAN,lw=2,label='EKF-SLAM')
        ax.set_ylabel(ylabel);ax.grid();ax.legend(loc='upper left')
    b.set_xlabel('Elapsed time (s)')
    fig.tight_layout(h_pad=2.0)
    save(fig,'03_position_and_heading_errors.png')

def fig_five_cones():
    cm,counts,truth=five_cone_demo()
    fig,(a,b)=plt.subplots(1,2,figsize=(10.5,4.8),gridspec_kw={'width_ratios':[1.9,1.]})
    a.set_title('TASK 3  /  REPEATED LANDMARK MAPPING',loc='left',pad=15)
    for x,y,color in truth:
        a.scatter(x,y,c=COLORS[color],s=160,marker='o',edgecolor=INK,zorder=3)
    for cone in cm.cones:
        a.scatter(cone.x,cone.y,c=COLORS[cone.color],s=100,marker='x',linewidths=2.8,zorder=5)
    for x in [0,2,4,6]:
        a.scatter(x,0,c=INK,s=50,marker='s')
    a.set(xlim=(-1,23),ylim=(-4,5),xlabel='World X (m)',ylabel='World Y (m)')
    a.grid();a.set_aspect('equal','box')
    a.text(.02,.04,'Circle: physical cone  /  X: map estimate',transform=a.transAxes,size=9)
    b.plot([1,2,3,4],counts,marker='o',c=CYAN,lw=2.5,markersize=8)
    b.set(xlim=(.7,4.3),ylim=(0,7),xlabel='Observation pass',ylabel='Mapped cone entries',xticks=[1,2,3,4],yticks=[0,1,2,3,4,5,6])
    b.axhline(5,c=RED,linestyle=':',label='Expected = 5');b.grid();b.legend()
    fig.tight_layout();save(fig,'04_five_cone_mapping.png')

def fig_association():
    naive,aware=association_failure_demo()
    fig,ax=plt.subplots(figsize=(7,4.8));ax.bar(['No color check','Color-aware'],[len(naive.cones),len(aware.cones)],color=[RED,CYAN],width=.5)
    ax.axhline(2,color=INK,ls='--',lw=1,label='Actual: two distinct cones')
    ax.set(ylim=(0,2.8),ylabel='Number of mapped cone entities',title='TASK 3  /  ASSOCIATION FAILURE CASE')
    ax.grid(axis='y');ax.legend();save(fig,'05_association_failure_case.png')

def fig_robustness(summary):
    names=['Base','High noise','Low detection']
    labels=['base','high_noise','dropout']
    dr=[summary[x]['dead_reckoning']['position_rmse_m'] for x in labels]
    slam=[summary[x]['ekf_slam']['position_rmse_m'] for x in labels]
    x=np.arange(3)
    fig,ax=plt.subplots(figsize=(9.5,5.4))
    bars=ax.bar(x-.19,dr,.38,label='Dead reckoning',color=RED)
    ax.bar(x+.19,slam,.38,label='EKF-SLAM',color=CYAN)
    for bar,val in zip(bars,dr):ax.text(bar.get_x()+bar.get_width()/2,val+.09,f'{val:.2f}',ha='center',fontsize=9)
    for i,v in enumerate(slam):ax.text(x[i]+.19,v+.09,f'{v:.2f}',ha='center',fontsize=9)
    ax.set(xticks=x,xticklabels=names,ylabel='Position RMSE (m)',title='OPEN CHALLENGE  /  NOISE & DROPOUT STRESS TEST')
    ax.legend();ax.grid(axis='y');save(fig,'06_noise_and_dropout_comparison.png')

def main():
    scenarios={'base':generate(),
               'high_noise':generate(label='high_noise',seed=43,speed_noise=.25,
                   turn_noise=.023,range_noise=.29,bearing_noise=.05,speed_bias=.11,turn_bias=.014),
               'dropout':generate(label='dropout',seed=44,detect_prob=.38)}
    summary={}
    main_result=None
    for name,d in scenarios.items():
        for key,table in d.items():
            if isinstance(table,pd.DataFrame):
                table.to_csv(ROOT/'data'/f'{name}_{key}.csv',index=False)
        out,slam,cone_map,results=run_estimators(d)
        out.to_csv(FIG/f'{name}_estimates.csv',index=False)
        pd.DataFrame(slam.landmarks(),columns=['x','y','color']).to_csv(FIG/f'{name}_slam_map.csv',index=False)
        pd.DataFrame([vars(c) for c in cone_map.cones]).to_csv(FIG/f'{name}_simple_map.csv',index=False)
        summary[name]=results
        if name=='base':main_result=(d,out)
    d,df=main_result
    known_map_est,f=run_known_map(d,backend='native')
    summary['known_map_oracle_benchmark']=metrics(known_map_est,d['truth'][['x','y','yaw_rad']].to_numpy())
    summary['known_map_warning']='Benchmark uses exact simulated cone map and is NOT an unknown-track estimator.'
    _,counts,truth=five_cone_demo()
    naive,aware=association_failure_demo()
    summary['task_3_five_cone_pass_counts']=counts
    summary['task_3_nearby_opposite_colors']={'distance_apart_m':.16,
         'naive_map_entries':len(naive.cones),'color_aware_map_entries':len(aware.cones)}
    summary['source']='Synthetic simulator only; no real FSDS recorded dataset supplied.'
    (FIG/'summary_metrics.json').write_text(json.dumps(summary,indent=2))
    fig_frames();fig_trajectory(d,df,known_map_est);fig_error(df);fig_five_cones();fig_association();fig_robustness(summary)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
