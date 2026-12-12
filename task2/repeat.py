"""Independent base-noise repeats plus one continuous 60 s two-lap handoff."""
from validate import *
from ubfalcons.ekf_slam import EKFSLAM


def two_laps():
    a,b = generate(),generate(seed=142)
    b['odom']['time_s'] += 30
    b['odom']['step'] += 150
    b['observations']['step'] += 150
    path = ROOT/'two_laps'
    path.mkdir(exist_ok=True)
    od,ob = [pd.concat([a[k],b[k]],ignore_index=True) for k in ('odom','observations')]
    ob = ob[OBS]
    ob.to_csv(path/'detections.csv',index=False)
    od.to_csv(path/'odom.csv',index=False)
    p,log = replay(od,ob)
    p.to_csv(path/'poses.csv',index=False)
    log.to_csv(path/'audit.csv',index=False)
    map_csv(['--poses',str(path/'poses.csv'),'--observations',str(path/'detections.csv'),'--out',str(path/'map.json')])


def compare(seed):
    d = generate(seed=seed)
    obs = d['observations'][OBS]
    odo = d['odom']
    p,_ = replay(odo,obs)
    scans = {k:list(g[OBS[1:]].itertuples(index=False,name=None)) for k,g in obs.groupby('step')}
    f = EKFSLAM()
    old = [f.x.copy()]
    for k,t,v,w,dt in odo.itertuples(index=False,name=None):
        f.predict(v,w,dt)
        f.observe(scans.get(k,[]))
        old.append(f.x[:3].copy())
    dr = integrate(odo[['v_mps','yaw_rate_rps','dt_s']].values)
    truth = d['truth'][['x','y']].values
    return [seed]+[np.sqrt(np.mean(np.sum((x[:,:2]-truth)**2,axis=1))) for x in [dr,np.array(old),p[['x','y']].values]]


if __name__=='__main__':
    two_laps()
    out = pd.DataFrame([compare(i) for i in range(50,60)],columns=['seed','dr','week1','task2'])
    print(out, out.mean())
    out.to_csv(ROOT/'repeats.csv',index=False)
