import jax,jax.numpy as j
import numpy as np
from scipy.spatial.transform import Rotation
from itertools import product
xyz=[[0,0,.123],[0,0,0],[.28503,0,0],[-.02198,-.25075,0],[0,0,0],[.000088259,-.091,0]]
rpy=[[0,0,0],[1.5707963,-.1357866,-3.1415926],[0,0,-1.7938494],[1.5707963,0,0],[-1.5707963,0,0],[1.5707963,0,0]]
rot=Rotation.from_euler('xyz',rpy).as_matrix().astype('f')
base=np.array(list(product([-18,18],[-20,20],[8,20,32,44])),dtype='f')*.001
finger=[]
for t,w,z in zip([0,10,16.5,25,50,71],[10,12.7,13.6,14.8,20,28],[0,0,0,.7,1.85,2]):
 for x,h in product([-.8*w,.8*w],[z,z+2]):finger.append([x,-t,h])
finger=np.array(finger,dtype='f')*.001
def travel(g):
 return j.interp(g,j.array([0,.0421,.054,.0591,.0645,.071,.0752,.0794,.0858,.0918,.0977,.1]),j.array([0,.0335,.0425,.0495,.0563,.0638,.0685,.0734,.0803,.0859,.092,.094]))
def points(q,measured=False):
 q=j.asarray(q,j.float32)
 R=j.eye(3);p=j.zeros(3)
 for i in range(6):
  p=p+R@j.array(xyz[i])
  c=j.cos(q[...,i]);s=j.sin(q[...,i]);z=j.zeros_like(c)
  R=R@j.array(rot[i])@j.stack([c,-s,z,s,c,z,z,z,z+1],-1).reshape(c.shape+(3,3))
 p=p+.0045*R[...,2]
 def world(a):return p[...,None,:]+a@R.swapaxes(-1,-2)
 f=j.array(finger)
 parts=[world(j.array(base))]
 for i,sign in enumerate([1,-1]):
  g=sign*q[...,7+i] if measured else travel(q[...,6])/2
  local=f@j.array([[sign,0,0],[0,0,1],[0,-sign,0]],dtype=j.float32)
  parts.append(world(local+j.stack([g*0,-sign*g,g*0+.138],-1)[...,None,:]))
 return j.concatenate(parts,-2)
def losses(x,t,v,u,a,lo,hi):
 def decode(z):return (z[...,:7]+1)*.5*(hi-lo+1e-6)+lo
 diff=points(decode(x-t*v))-points(decode(a))
 return j.mean((v-u)**2,-1),j.mean(j.sum((diff/.01)**2,-1),-1)
