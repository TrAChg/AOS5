import numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
def knap(pi,w,W):
    n=len(w); best=[0.0]*(W+1); ch=[-1]*(W+1)
    for c in range(1,W+1):
        best[c]=best[c-1]; ch[c]=-1
        for i in range(n):
            if w[i]<=c and best[c-w[i]]+pi[i]>best[c]+1e-12:
                best[c]=best[c-w[i]]+pi[i]; ch[c]=i
    a=[0]*n; c=W
    while c>0:
        if ch[c]==-1: c-=1
        else: a[ch[c]]+=1; c-=w[ch[c]]
    return best[W],a
def cg(W,w,d):
    n=len(w); P=[[ (W//w[i]) if j==i else 0 for j in range(n)] for i in range(n)]
    log=[]
    while True:
        A=np.array(P).T
        r=linprog(np.ones(len(P)),A_ub=-A,b_ub=-np.array(d),bounds=(0,None),method="highs")
        pi=-r.ineqlin.marginals
        v,a=knap(pi,w,W)
        log.append((r.fun,1-v,len(P)))
        if 1-v>-1e-6: break
        P.append(a)
    A=np.array(P).T
    m=milp(np.ones(len(P)),constraints=LinearConstraint(A,lb=d),integrality=np.ones(len(P)),bounds=Bounds(0,np.inf))
    return r.fun,log,P,m.fun,np.ceil(r.fun-1e-9)
lp,log,P,ip,_=cg(100,[45,36,31,14],[97,610,395,211])
for l in log: print(l)
print("LP",lp,"IP",ip,"patterns",len(P))
# compact LP bound
print("sum w d / W", (45*97+36*610+31*395+14*211)/100)
