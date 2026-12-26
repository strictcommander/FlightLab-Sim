"""刚体运动、多相机和三维点的共同重投影优化。尺度固定为一个观测基线。"""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy import sparse
from scipy.sparse.linalg import spsolve


def project_rows(v,k,coeff,deriv=False):
    # 方形像素，主点已给出，径向畸变与背景自标定保持相同的参数化。
    x=v[:,:2]/v[:,2:]
    q=np.sum(x**2,axis=1,keepdims=True)
    radial=1+coeff[:,0:1]*q+coeff[:,1:2]*q*q
    f=k[:,0,0,None]
    centered=f*radial*x
    uv=centered+k[:,:2,2]
    if not deriv:
        return uv
    eye=np.broadcast_to(np.eye(2),(len(x),2,2))
    dd=radial[:,:,None]*eye+(2*coeff[:,0:1]+4*coeff[:,1:2]*q)[:,:,None]*x[:,:,None]*x[:,None,:]
    j=dd@np.concatenate((eye,-x[:,:,None]),axis=2)*(f/v[:,2:])[:,:,None]
    return uv,j,np.stack((centered,f*q*x,f*q*q*x),axis=-1)


def camera_rows(rig,xyz,rot,pos,fi,ci,pi):
    x=np.einsum('nij,nj->ni',rot[fi],xyz[pi])
    y=x+pos[fi]
    v=np.einsum('nij,nj->ni',rig['R'][ci],y)+rig['t'][ci]
    return x,y,v


def reprojection(rig,xyz,rot,pos,fi,ci,pi,uv):
    _,_,v=camera_rows(rig,xyz,rot,pos,fi,ci,pi)
    z=project_rows(v,rig['K'][ci],rig['dist'][ci])
    return z-uv,v[:,2]


def linearize(rig,xyz,rot,pos,fi,ci,pi,uv,scale):
    x,y,v=camera_rows(rig,xyz,rot,pos,fi,ci,pi)
    if np.any(v[:,2]<=0):
        raise ValueError('存在非正深度的输入观测')
    pred,j,kin=project_rows(v,rig['K'][ci],rig['dist'][ci],True)
    error=pred-uv
    w=1/np.sqrt(1+np.sum(error**2,axis=1)/scale**2)
    j*=w[:,None,None]
    jt=j@rig['R'][ci]
    jp=jt@rot[fi]
    jf=np.concatenate((np.cross(x[:,None,:],jt),jt),axis=2)
    jc=np.concatenate((np.cross((v-rig['t'][ci])[:,None,:],j),j,kin*w[:,None,None]),axis=2)
    return error*w[:,None],jp,jf,jc


def bsr_mat(values,indices,n):
    return sparse.bsr_matrix((values,indices.astype(np.int32),np.arange(len(indices)+1,dtype=np.int32)),
                             shape=(len(indices)*values.shape[1],n*values.shape[2]))


def normal(state,data,scale,active):
    rig,xyz,rot,pos=state
    fi,ci,pi,uv=data
    residual,jp,jf,jc=linearize(*state,*data,scale)
    nn=len(xyz)
    h=np.empty((nn,3,3))
    g=np.empty((nn,3))
    for i in range(3):
        g[:,i]=np.bincount(pi,(jp[:,:,i]*residual).sum(axis=1),minlength=nn)
        for j in range(i,3):
            h[:,i,j]=h[:,j,i]=np.bincount(pi,(jp[:,:,i]*jp[:,:,j]).sum(axis=1),minlength=nn)
    jx=bsr_mat(jp,pi,nn)
    jo=sparse.hstack((bsr_mat(jf,fi,len(rot)),bsr_mat(jc,ci,len(rig['R']))),format='csr')[:,active]
    return h,g.ravel(),(jx.T@jo).tocsr(),(jo.T@jo).tocsc(),jo.T@residual.ravel()


def solve(blocks,damping):
    h,g,c,d,v=blocks
    reg=h.copy()
    diag=np.arange(3)
    reg[:,diag,diag]*=1+damping
    inv=np.linalg.inv(reg)
    n=len(h)
    a=sparse.bsr_matrix((inv,np.arange(n,dtype=np.int32),np.arange(n+1,dtype=np.int32)),shape=(n*3,n*3))
    ct=c.T@a
    reduced=d+sparse.diags(damping*d.diagonal())-ct@c
    delta=spsolve(reduced.tocsc(),ct@g-v)
    dx=-a@(g+c@delta)
    if not np.isfinite(delta).all() or not np.isfinite(dx).all():
        raise ValueError('法方程秩亏')
    return dx.reshape(-1,3),delta


def apply(state,dx,delta,idx,anchor):
    rig,xyz,rot,pos=state
    m=len(rot)*6
    step=np.zeros(m+9*len(rig['R']))
    step[idx]=delta
    df=step[:m].reshape(-1,6)
    dc=step[m:].reshape(-1,9)
    r2={k:v.copy() for k,v in rig.items()}
    r2['R']=Rotation.from_rotvec(dc[:,:3]).as_matrix()@rig['R']
    r2['t']+=dc[:,3:6]
    r2['K'][:,:2,:2]*=np.exp(dc[:,6])[:,None,None]
    r2['dist'][:,:2]+=dc[:,7:9]
    if anchor is not None:
        # 固定一条基线长度，保持相对量纲；外参各自旋转和平移仍可修正。
        a,b=anchor
        c0=-rig['R'][a].T@rig['t'][a]
        c1=-rig['R'][b].T@rig['t'][b]
        d=-r2['R'][b].T@r2['t'][b]-c0
        r2['t'][b]=-r2['R'][b]@(c0+d*(np.linalg.norm(c1-c0)/np.linalg.norm(d)))
    return r2,xyz+dx,Rotation.from_rotvec(df[:,:3]).as_matrix()@rot,pos+df[:,3:]


def loss(state,data,scale):
    e,depth=reprojection(*state,*data)
    if np.any(depth<=0):
        return np.inf
    return float(np.log1p((e**2).sum(axis=1)/scale**2).sum()*scale**2/2)


def refine(state,data,reference,*,anchor=None,intrinsics=False,scale=1.5,steps=20):
    rig,xyz,rot,pos=state
    fi,ci,pi,uv=data
    if np.any(rig['dist'][:,2:]!=0):
        raise ValueError('畸变模型不相符')
    if np.bincount(pi,minlength=len(xyz)).min()<2:
        raise ValueError('有三维点缺少第二个观测')
    if np.bincount(fi,minlength=len(pos)).min()<4:
        raise ValueError('运动姿态支持不足')
    pose=np.ones((len(pos),6),bool)
    pose[reference]=False
    cam=np.zeros((len(rig['R']),9),bool)
    if anchor is not None:
        a,b=anchor
        cam[np.unique(ci),:6]=True
        cam[a,:6]=False
        # 以绝对值最大的基线分量作局部尺度约束，之后恢复欧氏长度。
        t=rig['t'][b]-rig['R'][b]@rig['R'][a].T@rig['t'][a]
        cam[b,3+np.argmax(abs(t))]=False
    if intrinsics:
        cam[np.unique(ci),6:8]=True
    idx=np.flatnonzero(np.r_[pose.ravel(),cam.ravel()])
    mu=1e-3
    hist=[loss(state,data,scale)]
    for _ in range(steps):
        blocks=normal(state,data,scale,idx)
        while mu<1e8:
            dx,delta=solve(blocks,mu)
            trial=apply(state,dx,delta,idx,anchor)
            value=loss(trial,data,scale)
            if value<hist[-1]:
                state=trial
                hist.append(value)
                mu=max(mu/3,1e-12)
                break
            mu*=8
        if mu>=1e8 or (len(hist)>1 and hist[-2]-hist[-1]<max(1e-10,1e-8*hist[-2])):
            break
    return state,hist
