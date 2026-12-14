"""Reproduce the coupled-system theory checks and matched simulations.

Run: python experiments/run_study.py --out results
Only simulated plants and explicitly recorded computational experiments are used.
"""
from __future__ import annotations
import argparse,csv,json,time,platform,sys
from pathlib import Path
from itertools import product,combinations
from fractions import Fraction as F
import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.linalg import solve_discrete_are
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from contracts import Contract,exact_budget,vertex_budget,project,random_contract,serialise


def write_json(path,obj):
    def convert(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(obj,indent=2,default=convert))


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)


def example(radius_scale=1.):
    return Contract(np.array([[1.,1.],[-1.,1.]]),np.ones(2),np.ones(2),
        np.zeros(2),np.array([.8,.8]),np.array([.07,.11]),
        radius_scale*np.array([.10,.05]),np.ones(2),np.array([1.2,1.2]))


def rational_example():
    A=[[F(1),F(1)],[-F(1),F(1)]];rho=[F(4,5)]*2
    eta=[F(7,100),F(11,100)];rows=[]
    for scale in [0,1]:
        R=[scale*F(1,10),scale*F(1,20)];M=[1-r for r in R]
        D=[sum(abs(A[i][j])*R[j] for j in range(2))-eta[i] for i in range(2)]
        for sigma in product((-1,0,1),repeat=2):
            value=sum(D[i] for i in range(2) if sigma[i])
            m=[]
            for j in range(2):
                c=sum(A[i][j]*sigma[i] for i in range(2))
                d=rho[j] if sigma[j] else F(0)
                t=sigma[j]*R[j]
                candidates=[-M[j],M[j]]
                if abs(t)<=M[j]:candidates.append(-t)
                vals=[c*x-d*abs(x+t) for x in candidates]
                k=max(range(len(vals)),key=vals.__getitem__)
                value+=vals[k];m.append(candidates[k])
            rows.append({'radius_scale':scale,'sigma1':sigma[0],'sigma2':sigma[1],
                         'value_fraction':str(value),'value':float(value),
                         'm1':str(m[0]),'m2':str(m[1])})
    return rows


def lp_minimum_effort(c,m,r):
    # Independent LP from individual physical-state vertices, not interval formulas.
    corners=np.array(list(product(*[(m[j]-r[j],m[j]+r[j]) for j in range(c.n)])))
    mat=[];rhs=[];n=c.n
    for x in corners:
        ax=c.A@x
        for i in range(n):
            row=np.zeros(2*n);row[i]=c.b[i]
            mat.append(row);rhs.append(c.rho[i]*abs(x[i])+c.eta[i]-c.W[i]-ax[i])
            mat.append(-row);rhs.append(c.rho[i]*abs(x[i])+c.eta[i]-c.W[i]+ax[i])
    for i in range(n):
        row=np.zeros(2*n);row[i]=1;row[n+i]=-1
        mat.append(row);rhs.append(0.)
        row=np.zeros(2*n);row[i]=-1;row[n+i]=-1
        mat.append(row);rhs.append(0.)
    bounds=[(-c.U[i],c.U[i]) for i in range(n)]+[(0,None)]*n
    sol=linprog(np.r_[np.zeros(n),c.gamma],A_ub=np.asarray(mat),b_ub=np.asarray(rhs),bounds=bounds,method='highs')
    if not sol.success:raise RuntimeError(sol.message)
    return sol.fun


def audits(out):
    rng=np.random.default_rng(20261211);rows=[];lp_errors=[]
    for k in range(500):
        n=2+k%4
        c=random_contract(rng,n,('signed','balanced','positive')[k%3])
        dual=exact_budget(c);geom,m,nv=vertex_budget(c)
        actual=c.gamma@c.minimum_magnitudes(dual['centre'],c.rbar)
        err=max(abs(dual['budget']-geom),abs(actual-dual['budget']))
        if err>1e-9:raise AssertionError(('Dual/vertex disagreement',k,err))
        if k<200:
            r=rng.uniform(size=n)*c.rbar
            m=rng.uniform(-1,1,n)*(c.X-r)
            lp=lp_minimum_effort(c,m,r)
            direct=c.gamma@c.minimum_magnitudes(m,r)
            lp_errors.append(abs(lp-direct))
        rows.append({'index':k,'n':n,'class':('signed','balanced','positive')[k%3],
                     'exact_budget':dual['budget'],'vertex_budget':geom,
                     'absolute_error':err,'branches':dual['branches'],'vertices':nv})
    write_csv(out/'independent_formula_audit.csv',rows)
    # The control-budget hardness identity is checked on weighted finite graphs.
    cuts=[]
    for k in range(40):
        n=3+k%6
        H=np.triu(rng.integers(0,5,(n,n)),1);H=H+H.T
        L=np.diag(H.sum(axis=1))-H
        c=Contract(L,np.ones(n),np.ones(n),np.zeros(n),np.zeros(n),np.zeros(n),np.zeros(n),np.ones(n))
        P=exact_budget(c)['budget'];cut=0
        for s in product((-1,1),repeat=n):
            s=np.asarray(s)
            cut=max(cut,int(np.sum(np.triu(H*(s[:,None]!=s[None,:]),1))))
        cuts.append({'index':k,'n':n,'budget':P,'four_maxcut':4*cut,'error':abs(P-4*cut)})
    write_csv(out/'maxcut_embedding_audit.csv',cuts)
    return {'formula_instances':500,'max_dual_vertex_error':max(r['absolute_error'] for r in rows),
            'independent_lp_instances':len(lp_errors),'max_lp_error':max(lp_errors),
            'graph_instances':len(cuts),'max_maxcut_identity_error':max(r['error'] for r in cuts)}


def structural_study(out):
    rng=np.random.default_rng(4751);rows=[];instances=[]
    for n in [2,4,6,8]:
        for kind in ['positive','balanced','signed']:
            for rep in range(20):
                c=random_contract(rng,n,kind)
                t=time.perf_counter();res=exact_budget(c);elapsed=time.perf_counter()-t
                c0=Contract(c.A,c.b,c.X,c.W,c.rho,c.eta,np.zeros(n),c.gamma,c.U)
                P0=exact_budget(c0)['budget'];P=res['budget'];sep=float(c.gamma@c.row_requirements)
                if kind in ('positive','balanced') and abs(P-sep)>1e-9:raise AssertionError('Balanced equality failed')
                if P<P0-1e-9 or P>sep+1e-9:raise AssertionError('Budget ordering failed')
                rows.append({'n':n,'class':kind,'replicate':rep,'perfect_information_budget':P0,
                    'exact_interval_budget':P,'separate_row_budget':sep,
                    'reduction_percent':100*(1-P/sep),'information_premium_percent':100*(P/P0-1),
                    'offline_seconds':elapsed})
                instances.append({'n':n,'class':kind,'replicate':rep,'contract':serialise(c),'certificate':res})
    write_csv(out/'structural_capacity_study.csv',rows)
    write_json(out/'structural_capacity_instances.json',instances)
    summary=[]
    for n in [2,4,6,8]:
        for kind in ['positive','balanced','signed']:
            rr=[r for r in rows if r['n']==n and r['class']==kind]
            summary.append({'n':n,'class':kind,'instances':len(rr),
                'median_reduction_percent':float(np.median([r['reduction_percent'] for r in rr])),
                'max_reduction_percent':max(r['reduction_percent'] for r in rr),
                'median_information_premium_percent':float(np.median([r['information_premium_percent'] for r in rr])),
                'median_offline_ms':float(np.median([r['offline_seconds'] for r in rr]))*1000})
    write_csv(out/'structural_capacity_summary.csv',summary)
    return summary


def qp_oracle_2d(v,lo,hi,P,gamma):
    """Independent exact-active-face projection in two dimensions.

    Exhausts the interior, edge projections and pairwise edge intersections
    of the box and all four linear halfspaces for weighted L1.
    """
    signs=np.array(list(product((-1,1),repeat=2)))
    H=np.vstack([np.eye(2),-np.eye(2),signs*gamma])
    z=np.r_[hi,-lo,np.full(4,P)]
    candidates=[]
    if np.all(H@v<=z+1e-11):return v.copy()
    for h,t in zip(H,z):
        u=v-(h@v-t)/(h@h)*h
        if np.all(H@u<=z+1e-10):candidates.append(u)
    for i,j in combinations(range(len(z)),2):
        Q=H[[i,j]]
        if abs(np.linalg.det(Q))<1e-12:continue
        u=np.linalg.solve(Q,z[[i,j]])
        if np.all(H@u<=z+1e-10):candidates.append(u)
    if not candidates:raise ValueError('Oracle polytope empty')
    cand=np.asarray(candidates);err=np.sum((cand-v)**2,axis=1)
    return cand[np.argmin(err)]


def train_nn(out):
    c=example();rng=np.random.default_rng(782)
    P=solve_discrete_are(c.A,np.diag(c.b),np.eye(2),.2*np.eye(2))
    K=np.linalg.solve(.2*np.eye(2)+np.diag(c.b)@P@np.diag(c.b),np.diag(c.b)@P@c.A)
    x=np.array(list(product(np.linspace(-1,1,25),repeat=2)))
    target=np.clip(-x@K.T,-c.U,c.U)
    W1=rng.normal(0,.5,(2,24));b1=np.zeros((1,24));W2=rng.normal(0,.15,(24,2));b2=np.zeros((1,2))
    params=[W1,b1,W2,b2];mom=[np.zeros_like(p) for p in params];var=[np.zeros_like(p) for p in params]
    for t in range(1,2001):
        hidden=np.tanh(x@W1+b1);yp=hidden@W2+b2;dy=2*(yp-target)/len(x)
        dh=(dy@W2.T)*(1-hidden**2)
        grad=[x.T@dh,dh.sum(axis=0,keepdims=True),hidden.T@dy,dy.sum(axis=0,keepdims=True)]
        for i,g in enumerate(grad):
            mom[i]=.9*mom[i]+.1*g;var[i]=.999*var[i]+.001*g*g
            params[i]-=.007*(mom[i]/(1-.9**t))/(np.sqrt(var[i]/(1-.999**t))+1e-8)
    pred=np.tanh(x@W1+b1)@W2+b2;rmse=float(np.sqrt(np.mean((pred-target)**2)))
    np.savez(out/'coupled_neural_proposer.npz',W1=W1,b1=b1,W2=W2,b2=b2,K=K)
    def nn(x):return (np.tanh(np.asarray(x)@W1+b1)@W2+b2).ravel()
    return nn,{'architecture':'2-24-2 tanh','training_samples':len(x),'iterations':2000,
               'seed':782,'training_rmse':rmse,'teacher':'componentwise-clipped nominal LQR','gain':K}


def matched_simulations(out,information_fraction=1.):
    out.mkdir(parents=True,exist_ok=True)
    if not 0 < information_fraction <= 1:
        raise ValueError('Information fraction must be in (0,1]')
    c=example();P=1.23;nn,training=train_nn(out)
    info_radius=information_fraction*c.rbar
    rows=[];trajectories=[];projection_errors=[]
    methods=['projection_8','projection_16','projection_24','active_face_qp']
    for scenario in ['delays','injected_faults']:
        for seed in range(80):
            for method in methods:
                rng=np.random.default_rng(90000+seed)
                x=rng.uniform(-.95,.95,2)
                errors=rng.uniform(-1,1,(120,2))*info_radius
                delays=rng.integers(0,7,120);drops=rng.random(120)<.1
                state=[x.copy()];inputs=[];pending=[];last=None;last_epoch=-1
                failures=0;worst_contract=-np.inf;maxbudget=0.;objective=0.;altered=0
                worst_cap=-np.inf;worst_state=-np.inf;worst_information=-np.inf
                contract_violations=0;resource_violations=0;cap_violations=0;information_failures=0
                for k in range(120):
                    y=x+errors[k]
                    v=nn(y)
                    if scenario=='injected_faults':
                        if 30<=k<70:v=np.array([2.,-2.])
                        if k%29==8:v=np.array([np.nan,1.])
                    if not drops[k]:pending.append((k+int(delays[k]),k,v.copy()))
                    due=[z for z in pending if z[0]<=k];pending=[z for z in pending if z[0]>k]
                    for packet in sorted(due,key=lambda z:z[1]):
                        if packet[1]>last_epoch:last_epoch=packet[1];last=packet[2]
                    raw=np.zeros(2) if last is None or not np.all(np.isfinite(last)) else last.copy()
                    L=np.maximum(-c.X,y-info_radius);H=np.minimum(c.X,y+info_radius)
                    m=(L+H)/2;r=(H-L)/2;lo,hi=c.interval(m,r)
                    info_residual=float(np.max(abs(x-m)-r))
                    worst_information=max(worst_information,info_residual)
                    information_failures+=int(info_residual>1e-9)
                    if method=='active_face_qp':u=qp_oracle_2d(raw,lo,hi,P,c.gamma)
                    else:u=project(raw,lo,hi,c.gamma,P,iterations=int(method.split('_')[1]))
                    if seed<4 and k<50 and method!='active_face_qp':
                        oracle=qp_oracle_2d(raw,lo,hi,P,c.gamma)
                        projection_errors.append({'scenario':scenario,'seed':seed,'scan':k,'method':method,
                            'action_error':float(np.linalg.norm(u-oracle)),
                            'objective_excess':float(.5*np.sum((u-raw)**2)-.5*np.sum((oracle-raw)**2))})
                    nxt=c.A@x+c.b*u
                    residual=float(np.max(abs(nxt)-c.rho*abs(x)-c.eta))
                    worst_contract=max(worst_contract,residual)
                    effort=float(c.gamma@abs(u));maxbudget=max(maxbudget,effort)
                    cap_residual=float(np.max(abs(u)-c.U));worst_cap=max(worst_cap,cap_residual)
                    state_residual=float(np.max(abs(nxt)-c.X));worst_state=max(worst_state,state_residual)
                    contract_violations+=int(residual>1e-9)
                    resource_violations+=int(effort>P+1e-9)
                    cap_violations+=int(cap_residual>1e-9)
                    objective+=float(x@x+.1*(u@u));altered+=int(np.max(abs(raw-u))>1e-9)
                    state.append(nxt.copy());inputs.append(u.copy());x=nxt
                    if np.any(abs(x)>c.X+1e-9):failures+=1;break
                rows.append({'scenario':scenario,'seed':seed,'method':method,'scans':len(inputs),
                    'unsafe':failures,'cost':objective,'max_contract_residual':worst_contract,
                    'maximum_resource':maxbudget,'intervention_fraction':altered/len(inputs),
                    'max_cap_residual':worst_cap,'max_state_residual':worst_state,
                    'max_information_residual':worst_information,
                    'contract_violations':contract_violations,'resource_violations':resource_violations,
                    'cap_violations':cap_violations,'information_failures':information_failures})
                if seed==0:trajectories.append({'scenario':scenario,'method':method,'states':state,'inputs':inputs})
    write_csv(out/'matched_closed_loop_trials.csv',rows)
    write_csv(out/'matched_projection_error.csv',projection_errors)
    write_json(out/'matched_trajectories.json',trajectories)
    summary=[]
    for scenario in ['delays','injected_faults']:
        for method in methods:
            rr=[r for r in rows if r['scenario']==scenario and r['method']==method]
            summary.append({'scenario':scenario,'method':method,'episodes':len(rr),
                'unsafe_episodes':sum(r['unsafe'] for r in rr),'scans':sum(r['scans'] for r in rr),
                'mean_cost':float(np.mean([r['cost'] for r in rr])),
                'median_cost':float(np.median([r['cost'] for r in rr])),
                'max_contract_residual':max(r['max_contract_residual'] for r in rr),
                'max_resource':max(r['maximum_resource'] for r in rr),
                'max_cap_residual':max(r['max_cap_residual'] for r in rr),
                'max_state_residual':max(r['max_state_residual'] for r in rr),
                'max_information_residual':max(r['max_information_residual'] for r in rr),
                'contract_violations':sum(r['contract_violations'] for r in rr),
                'resource_violations':sum(r['resource_violations'] for r in rr),
                'cap_violations':sum(r['cap_violations'] for r in rr),
                'information_failures':sum(r['information_failures'] for r in rr),
                'mean_intervention_fraction':float(np.mean([r['intervention_fraction'] for r in rr]))})
    write_csv(out/'matched_closed_loop_summary.csv',summary)
    return {'information_fraction':information_fraction,'training':training,'summary':summary,
            'projection_error_max_by_method':{m:max(r['action_error'] for r in projection_errors if r['method']==m) for m in methods[:-1]},
            'projection_objective_excess_max_by_method':{m:max(r['objective_excess'] for r in projection_errors if r['method']==m) for m in methods[:-1]}}


def make_plots(out,structural):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    c=example();r=c.rbar;M=c.X-r
    x=np.linspace(-M[0],M[0],241);y=np.linspace(-M[1],M[1],241)
    xx,yy=np.meshgrid(x,y);m=np.column_stack([xx.ravel(),yy.ravel()]);am=m@c.A.T;ar=np.abs(c.A)@r
    lo=(-am+ar-c.rho*np.abs(m-r)-c.eta+c.W)/c.b
    hi=(-am-ar+c.rho*np.abs(m+r)+c.eta-c.W)/c.b
    p=np.maximum.reduce([np.zeros_like(lo),lo,-hi])@c.gamma
    fig,ax=plt.subplots(1,2,figsize=(7.1,2.7),layout='constrained')
    mesh=ax[0].pcolormesh(xx,yy,p.reshape(xx.shape),shading='auto',cmap='viridis')
    ax[0].scatter([-.1],[.95],c='#ef483b',s=30,marker='o',label='worst box',clip_on=False,zorder=5)
    ax[0].set(xlabel='Information centre $m_1$',ylabel='Information centre $m_2$',title='Joint minimum effort')
    fig.colorbar(mesh,ax=ax[0],fraction=.05)
    scale=np.linspace(0,1,101);budget=[exact_budget(example(t))['budget'] for t in scale]
    ax[1].plot(scale,budget,color='#126a91',lw=2,label='Exact interval budget')
    ax[1].axhline(1.13,color='#d8922f',ls='--',label='Perfect information')
    ax[1].set(xlabel='Information-radius scale',ylabel='Shared budget',title='Cost of imperfect information')
    ax[1].legend(fontsize=7,loc='upper left')
    fig.savefig(out/'information_cost.pdf');fig.savefig(out/'information_cost.png',dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(3.5,2.5),layout='constrained')
    for kind,marker,color in [('positive','o','#4c8c69'),('balanced','s','#a78bba'),('signed','^','#126a91')]:
        rr=[r for r in structural if r['class']==kind]
        ax.plot([r['n'] for r in rr],[r['median_reduction_percent'] for r in rr],marker=marker,color=color,label=kind)
    ax.set(xlabel='State dimension',ylabel='Median budget reduction (%)',xticks=[2,4,6,8])
    ax.legend(fontsize=8);fig.savefig(out/'signed_capacity.pdf');fig.savefig(out/'signed_capacity.png',dpi=220);plt.close(fig)


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    central=example();cert=exact_budget(central)
    exact_rows=rational_example();write_csv(out/'rational_example_branches.csv',exact_rows)
    central_report={'contract':serialise(central),'certificate':cert,'perfect_budget':exact_budget(example(0))['budget'],
        'separate_budget':float(central.gamma@central.row_requirements),'reduction_percent':100*(1-cert['budget']/(central.gamma@central.row_requirements)),
        'radius_corner_budget':max(central.gamma@central.minimum_magnitudes(np.array(m),central.rbar) for m in product(*[[-x+r,x-r] for x,r in zip(central.X,central.rbar)]))}
    write_json(out/'central_example.json',central_report)
    audit=audits(out);print('Audit complete',audit,flush=True)
    structural=structural_study(out);print('Structural study complete',len(structural),flush=True)
    simulations=matched_simulations(out);print('Boundary-width matched simulations complete',flush=True)
    interior=matched_simulations(out/'interior_information',information_fraction=.2)
    write_json(out/'interior_information'/'simulation_summary.json',interior)
    print('Interior-width matched simulations complete',flush=True)
    make_plots(out,structural)
    report={'central':central_report,'audit':audit,'structural':structural,'simulations':simulations,'interior_simulations':interior,
        'environment':{'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__},
        'scope':'Synthetic discrete-time systems; host numerical computation; no PLC or HIL execution'}
    write_json(out/'study_summary.json',report)
    print(json.dumps({'central':central_report,'audit':audit,'structural':structural,'simulations':simulations},default=lambda x:x.tolist() if isinstance(x,np.ndarray) else float(x),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'results')
    main(p.parse_args().out)
