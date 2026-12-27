"""A new 252 m heightfield. Coordinates here are east/down-map in the top view, in metres."""
from pathlib import Path
import json,sys,math,random
import numpy as np
b=Path(sys.argv[1]).resolve()
assert not (b/'freeze.json').exists()
folder=b/'scene'
rng=random.Random(22122026)
def write(name,data):
    (folder/name).write_text(json.dumps(data,ensure_ascii=False,indent=1)+'\n')
y,x=np.mgrid[-126:127,-126:127].astype(float)
z=(.53*np.sin(x/14+y/26)+.38*np.sin(y/10-x/35)+.21*np.cos(x/8-y/7)
   +.075*np.sin(x/3.9)*np.sin(y/3.2)+.04*np.cos(y/2.4+x/2.7)
   +1.25*np.exp(-((y+35+.25*x)/14)**2)-.70*np.exp(-((y-37-5*np.sin(x/12))/10)**2)
   +(.00085*(np.maximum(np.hypot(x,y)-61,0)**2))*(1.6+.67*np.cos(y/11)+.25*np.sin(x/8)))
h=np.rint(z*256+32768).astype('<u2')
h.tofile(folder/'height.r16')
z=(h.astype(float)-32768)/256
def height(x,y):
    X,Y=math.floor(x),math.floor(y)
    u,v=x-X,y-Y
    return float(np.array([1-v,v])@z[Y+126:Y+128,X+126:X+128]@np.array([1-u,u]))
# Each mission has its own heading, staging bay, and visual occluders. No reference path in routes.json.
tasks={
 'slope':([(-29,-40),(-16,-39),(-2,-42),(12,-39)],0),
 'pass':([(24,-5),(9,-2),(-7,-6)],180),
 'gully':([(-21,29),(-9,34),(3,43),(17,40)],20)}
def distseg(q,a,b):
    ax,ay=a;vx=b[0]-ax;vy=b[1]-ay
    t=max(0,min(1,((q[0]-ax)*vx+(q[1]-ay)*vy)/(vx*vx+vy*vy)))
    return math.hypot(q[0]-ax-t*vx,q[1]-ay-t*vy)
routes={};segs=[];reserved=[(0,0)];launch=[]
for name,(pts,angle) in tasks.items():
    start=pts[0];a=math.radians(angle);c=math.cos(a);s=math.sin(a)
    def body(dx,dy):return start[0]+c*dx-s*dy,start[1]+s*dx+c*dy
    air=body(-3,-1.5)
    reserved.extend([*pts,air]);launch.extend([start,air])
    segs.extend(zip(pts,pts[1:]))
    def spawn(q,above):return dict(X=q[0],Y=q[1],Z=5.-height(*q)-above,Yaw=angle)
    def offset(q):
        dx=q[0]-start[0];dy=q[1]-start[1]
        return [dx*c+dy*s,dy*c-dx*s]
    routes[name]=dict(spawn=dict(Husky1=spawn(start,1.02),Drone1=spawn(air,1.65)),
        goals_world_xyz_m=[[a+1200,b-900,-height(a,b)] for a,b in pts[1:]],
        goal_offsets_body_xy_m=[offset(q) for q in pts[1:]],
        mission_contract=dict(route_id=name,goals=len(pts)-1,goal_tolerance_xy_m=1.,
         nominal_polyline_length_m=sum(math.dist(a,b) for a,b in zip(pts,pts[1:])),layout_revision='ridge_forest_v1',
         total_scope='Sequential stops on the selected route.'))
write('routes.json',routes)
# Independent landscape layer masks; concentrations on the ridge and in the leaf-filled depression.
openings=np.ones_like(x)
for px,py in reserved:
    openings=np.minimum(openings,np.clip((np.hypot(x-px,y-py)-1.8)/2.7,0,1))
grass=np.rint((91+49*np.sin(x/6+.55*np.sin(y/3))+39*np.cos(y/6-x/9))*openings).astype(int)
leaves=np.rint((108+62*np.sin(y/3+x/5)+39*np.sin(y/13))*(255-grass)/255*openings*.8).astype(int)
gravel=np.rint((60+32*np.cos(y/4+x/10))*(255-grass-leaves)/255*openings).astype(int)
for name,values in [('Grass',grass),('Leaves',leaves),('Gravel',gravel),('Dirt',255-grass-leaves-gravel)]:
    assert values.min()>=0 and values.max()<=255
    values.astype('u1').tofile(folder/(name+'.r8'))
rows=[];objects=[]
def put(k,px,py,scale,heading,feature):
    tree=k[0]=='T'
    base='SM_'+('Tree_M_' if tree else 'Rock_M_')+k[1:].zfill(2)
    r=(.56 if tree else {'R1':1.87,'R2':1.31,'R3':1.08}[k])*scale
    assert all(math.hypot(px-a,py-b)>r+1.7 for a,b in reserved), (k,px,py)
    rows.append(dict(id='RF_%04d'%len(rows),mesh=base,x=px,y=py,z=height(px,py)-(.13 if tree else .09)*scale,
            scale=scale,yaw=heading,feature=feature,r_est=r))
    objects.append((px,py,r))
# Place foreground occlusions individually, including two-sided rock groups and trees in the bends.
for feature,items in {
 'slope':[('T1',-22,-38.7,1.02),('R3',-21,-43,.85),('T4',-11,-44,1.06),('R2',-9,-40.8,1.03),
          ('T2',-7,-39,.98),('T1',4,-43,1.1),('R3',6,-38.9,.93),('T3',8,-37,1.02)],
 'pass':[('T2',19,-8,1.1),('R1',17,-3.2,1.27),('R3',17.2,-.9,1.2),('T1',15,-1,.97),
         ('R2',14,-7.9,1.19),('T4',11,-7,1.09),('T2',4,.2,1),('T1',1,-4.4,1.02),
         ('R2',1.1,-6.5,1.08),('R3',-3.1,-1.1,1),('T3',-4,-9.8,1.06)],
 'gully':[('R3',-16,32,.99),('T1',-16.8,33.8,1.07),('T3',-14,28.8,1.08),('R2',-6.6,39.5,1.12),
          ('T2',-4,37.6,1.1),('T4',-2.8,33.7,1.18),('R1',.6,36.9,1),('T1',0,44,1.14),
          ('T3',7.7,38.6,1.1),('R2',10.4,41.9,1.18),('T2',12.1,43.4,1.1),('R3',14,36.7,1)]}.items():
    for k,px,py,scale in items:put(k,px,py,scale,rng.randrange(360),feature)
for i in range(6500):
    px,py=[round(rng.uniform(-118,118),2) for _ in range(2)]
    d=min(distseg((px,py),a,b) for a,b in segs)
    near=d<14
    if d<3.75 or (d>52 and rng.random()<.73):continue
    if min(math.hypot(px-a,py-b) for a,b in reserved)<4.8:continue
    tree=rng.random()<.73
    k=rng.choice(['T1','T2','T3','T4']) if tree else rng.choice(['R1','R2','R3'])
    scale=round(rng.uniform(.94,1.24) if tree else rng.uniform(.55,1.12),3)
    gap=(4.9 if near else 6.8) if tree else 2.7
    if any((px-a)**2+(py-b)**2<(gap+r*.65)**2 for a,b,r in objects):continue
    put(k,px,py,scale,rng.randrange(360),'woodland')
# Outer service road along the north rim. Never intersects a route or staging area.
rows=[o for o in rows if abs(o['y']+72)>7 or abs(o['x'])>27]
write('north_road.json',[[a,-72,height(a,-72)+.06] for a in range(-20,21,5)])
write('objects.json',rows)
write('terrain.json',dict(center_ue_m=[1200,-900,0],player_start_ue_m=[1200,-900,5],size=253,pitch_m=1,
    map='/Game/RidgeForest/RidgeForest',seed=22122026,min_z_m=z.min(),max_z_m=z.max(),height_units_per_m=256,
    trees=sum('Tree' in o['mesh'] for o in rows),rocks=sum('Rock' in o['mesh'] for o in rows)))
print((folder/'terrain.json').read_text())
# Native placed sources. RuntimeLabelExport constructs the exact woody-section collision for these three meshes.
clutter={}
for name in ['SM_GrassTree_03','SM_Scatter_02_B','SM_Scatter_02_C']:
    woody='GrassTree' in name
    group=[]
    while len(group)<(124 if woody else 68):
        px,py=[round(rng.uniform(-57,57),2) for _ in range(2)]
        if min(math.hypot(px-a,py-b) for a,b in reserved)<3.8:continue
        if woody and min(distseg((px,py),a,b) for a,b in segs)<3.65:continue
        if any(math.hypot(px-a,py-b)<r+.7 for a,b,r in objects):continue
        group.append([px,py,height(px,py)+(-.005 if woody else .018),rng.randrange(360),round(rng.uniform(.71,1.),3)])
        objects.append((px,py,.55))
    clutter[name]=group
write('undergrowth.json',clutter)
