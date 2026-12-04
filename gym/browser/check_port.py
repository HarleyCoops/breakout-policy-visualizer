import json,subprocess,numpy as np,sys
import os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from browser_env import Env
rng=np.random.default_rng(1)
script=[{"c":int(rng.integers(2,7)),"vc":int(rng.choice([-1,1])),"actions":[int(a) for a in rng.integers(0,5,300)]} for _ in range(400)]
js=json.loads(subprocess.run(['node',os.path.join(os.path.dirname(os.path.abspath(__file__)),'jsref.js')],input=json.dumps(script),capture_output=True,text=True).stdout)
bad=0;steps=0
for ep,tr in zip(script,js):
    e=Env(ball_c=ep["c"],vc=ep["vc"]);
    for act,ref in zip(ep["actions"],tr):
        x=e.obs(); s=''.join(f'{i},' for i in np.nonzero(x)[0])
        ev=e.step(act); steps+=1
        mine=[s,ev,e.paddle,e.r,e.c,e.score]
        ref[1]=('brick' if ref[1] and ref[1].startswith('brick') else ('bounce' if ref[1]=='paddle bounce' else ref[1]))
        if mine!=ref: bad+=1; print('MISMATCH',mine[1:],ref[1:]); break
print('episodes',len(js),'steps compared',steps,'mismatching episodes',bad)
