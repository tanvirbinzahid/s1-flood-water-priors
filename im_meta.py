import zipfile, json, glob, os, numpy as np, pandas as pd
from datetime import datetime
R = 'dataset/ImpactMesh-Flood/'
ids = []
for f in ('test', 'val', 'train'): ids += [l.strip() for l in open(R + f'split/impactmesh_flood_{f}.txt')]
split = {}
for f in ('train', 'val', 'test'):
    for l in open(R + f'split/impactmesh_flood_{f}.txt'): split[l.strip()] = f
def meta(n):
    z = zipfile.ZipFile(R + 'data/S1RTC/' + n + '_S1RTC.zarr.zip'); a = json.loads(z.read('.zattrs')); z.close()
    dt = [datetime.fromisoformat(s.replace('Z', '+00:00')) for s in a['datetime'].split(';')]
    orb = a['sat_relative_orbit'].split(';'); st = a['sat_orbit_state'].split(';'); plat = a['platform'].split(';')
    return dt, orb, st, plat, a['center_lat'], a['center_lon']
rows = []
for n in ids:
    dt, orb, st, plat, la, lo = meta(n)
    d = lambda i, j: (dt[j] - dt[i]).total_seconds() / 86400
    doy = lambda t: t.timetuple().tm_yday
    sd = abs(doy(dt[2]) - doy(dt[1])); sd = min(sd, 365 - sd)
    rows.append(dict(id=n, split=split[n], event=n.split('_')[0], lat=la, lon=lo, gap21=d(1, 2), gap10=d(0, 1), gap32=d(2, 3), season_diff=sd, same_orbit=(orb[1] == orb[2]), same_state=(st[1] == st[2]),
                     same_plat=(plat[1] == plat[2]), event_doy=doy(dt[2]), t_event=dt[2].isoformat()))
D = pd.DataFrame(rows); D.to_csv('im_meta.csv', index=False)
print(len(D), 'chips'); print(D[['gap21', 'gap10', 'gap32', 'season_diff']].describe().round(1).to_string())
print('same relative orbit (pre-event vs event):', D.same_orbit.mean().round(3), ' same pass dir:', D.same_state.mean().round(3), ' same platform:', D.same_plat.mean().round(3))
