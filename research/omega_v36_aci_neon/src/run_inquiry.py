"""Small operational inquiry with frozen alternatives and persistent adequacy."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import math
import sys
import time

from common_aci import SPEC, dump, np, paired, holm, roots, run_dir, seed, sha
from core_aci import ridge
from evidence_bku import Bet
from world_aci import ACTIONS
from active_sri import score

HORIZON = 96
ALPHA = .05
CAP = .85
RISK_LIMIT = .035


class World:
    def __init__(self, family, root):
        self.family = family
        self.changes = {"sustained":[440],"fast":[112,216,278,372,436],
                        "noisy":[210,410],"noInfo":[],"bothWrong":[222],
                        "recurrence":[160,310,450]}[family]
        self.states = [0,1,0,2,1,0][:len(self.changes)+1]
        if family=="bothWrong":
            self.states=[0,2]
        self.n=576
        rng=np.random.default_rng(seed("aci-inquiry",family,root))
        self.sensor=rng.uniform(-1,1,self.n)
        self.selector=rng.random(self.n)
        self.noise=rng.normal(size=(self.n,len(ACTIONS)))
        self.panel=np.tile(ACTIONS,10)
        self.panel_sensor=np.repeat(np.linspace(-.9,.9,10),5)
        self.flip=float(rng.choice([-1.,1.]))

    def observe(self,t,previous_action):
        return float(np.clip(.8*self.sensor[t]+.25*previous_action,-1,1))

    def law(self,t,x,a):
        state=self.states[np.searchsorted(self.changes,t,side="right")]
        if self.family=="noInfo":
            return np.zeros_like(a)+.12*x
        effect = self.flip*np.array([.82,-.82,.72])[state]
        return np.clip(.14*x+effect*np.square(a)+(.62*x if state==2 else 0),-1,1)

    def step(self,t,x,i):
        a=ACTIONS[i]
        s=.22 if self.family=="noisy" and i==4 else .065
        return float(np.clip(self.law(t,x,a)+s*self.noise[t,i],-1,1))


def basis(s, actions):
    return np.stack([np.ones_like(actions), np.broadcast_to(s,actions.shape),
                     actions, actions**2, s*actions],axis=-1)


def predict(beta, feature):
    return np.clip(feature@beta,-1,1)


@dataclass
class Question:
    first: int
    number: int
    pair: tuple
    bet: Bet


def question_action(arm, diff):
    if arm=="Random":
        return np.full(5,.2)
    i=4 if arm=="Fixed" else int(np.argmax(diff))
    p=np.full(5,.05)
    p[i]+=.75
    return p


def contrast_truth(env, t, pair):
    beta_u,beta_v=pair
    x=basis(env.panel_sensor,env.panel)
    y=env.law(t,env.panel_sensor,env.panel)
    u,v=predict(beta_u,x),predict(beta_v,x)
    z=np.array([score(a,b,c,CAP) for a,b,c in zip(u,v,y)])
    return {"mean_fixed_panel":float(np.mean(z)), "max":float(max(z)), "min":float(min(z))}


def finish(env,q,t,reason,doses,questions):
    decision=q.bet.decision
    # Evaluator never influences future actions, inference or eligibility.
    truth=contrast_truth(env,q.first,q.pair)
    altered=any(q.first<c<=t for c in env.changes)
    good=(decision and not altered and (decision*truth["mean_fixed_panel"]>0)
          and (truth["min"]>=-.0001 if decision==1 else truth["max"]<=.0001))
    questions.append({"number":q.number,"first":q.first,"stop":t,"stop_reason":reason,
                      "used":q.bet.n,"decision":decision,"wealth":q.bet.wealth.tolist(),
                      "true_changed":altered,"correct_fixed_panel_and_direction":bool(good),
                      "truth":truth,"prefix":[v.tolist() for v in q.pair],"action_counts":doses.tolist()})


def isolated_stop(env,q,policy,previous):
    q=Question(q.first,q.number,q.pair,Bet(q.bet.threshold))
    counts=np.zeros(5,dtype=int)
    for t in range(q.first,min(env.n,q.first+HORIZON)):
        s=env.observe(t,previous)
        pred=[predict(beta,basis(s,ACTIONS)) for beta in q.pair]
        p=question_action(policy,np.abs(pred[0]-pred[1]))
        i=min(4,int(np.searchsorted(np.cumsum(p),env.selector[t],side="right")))
        previous=float(ACTIONS[i])
        outcome=env.step(t,s,i)
        counts[i]+=1
        q.bet.update(score(pred[0][i],pred[1][i],outcome,CAP))
        if q.bet.decision:
            break
    row=[]
    finish(env,q,t,"evidence" if q.bet.decision else "budget",counts,row)
    return row[0]


def life(env, arm):
    starts, questions, records, checkpoints, events = [],[],[],[],[]
    q=doses=None
    current=backup=None
    terminated=False
    monitoring_started=None
    monitor_index=0
    theta=np.zeros(5)
    recent_costs=[]
    life_cpu=0.
    next_open=48
    x,y=[],[]
    changes=[]
    monitor=[]
    previous=0.
    counter=None
    first_assignment=None
    for t in range(env.n):
        tick=time.process_time()
        s=env.observe(t,previous)
        all_x=basis(s,ACTIONS)
        if t % 8 == 0 and t:
            x_, y_=np.asarray(x),np.asarray(y)
            theta=ridge(x_[-24:],y_[-24:],.25)
            if t==80 and arm!="NoQuestion":
                current=ridge(x_[:80],y_[:80],.25)
                first_assignment=current.copy()
                monitoring_started=t
                monitor_index+=1
                monitor=[0.,0.]
                checkpoints.append({"at":t,"reason":"prefix_fit","beta":current.tolist()})
            if counter is not None and t-counter>=24:
                if arm!="NoRevision":
                    current=ridge(x_[counter:t],y_[counter:t],.25)
                    checkpoints.append({"at":t,"reason":"counterexample_fit","beta":current.tolist(),
                                        "parent_preserved":backup.tolist()})
                    events.append({"at":t,"event":"revision","counterexample_at":counter})
                    monitor_index+=1
                    monitor=[0.,0.]
                    monitoring_started=t
                counter=None
            old=ridge(x_[-120:-16],y_[-120:-16],.25) if t>=32 else theta
            if t>=56:
                diff=abs(predict(old,all_x)-predict(theta,all_x))
                evid=float(np.mean((y_[-16:]-predict(old,x_[-16:]))**2))
                if evid>.20 and (not changes or t-changes[-1]>=64):
                    changes.append(t)
            if q is None and arm not in {"Passive","NoQuestion","Persistent","StopOnWin","NoRevision"} and t>=next_open and t<env.n-8:
                # Estimated persistence depends only on past alarm times, including the current age.
                waiting=t-(changes[-1] if changes else 0)
                gaps=np.diff([0,*changes]).tolist()
                mean_life=(192+sum(gaps)+waiting)/(1+len(gaps)+.5)
                d=float(np.max(abs(predict(old,all_x)-predict(theta,all_x))))
                i=len(starts)+1
                threshold=2*i*(i+1)/ALPHA
                estimated=16*math.log(threshold)*(.075+np.mean(recent_costs[-32:] or [.04]))/max(d*d,1e-9)
                early = arm!="Late"
                if d>(.19 if early else .36) and estimated<=HORIZON and (not early or estimated<=mean_life):
                    pair=old.copy(),theta.copy()
                    q=Question(t,i,pair,Bet(threshold))
                    starts.append((q,previous))
                    doses=np.zeros(5,dtype=int)
        p=np.full(5,.2)
        preds=None
        if q is not None:
            preds=[predict(f,all_x) for f in q.pair]
            p=question_action(arm,abs(preds[0]-preds[1]))
        i=min(4,int(np.searchsorted(np.cumsum(p),env.selector[t],side="right")))
        obs=env.step(t,s,i)
        current_pred=float(predict(theta if current is None else current,all_x[i]))
        recent_costs.append((current_pred-obs)**2)
        x.append(all_x[i]); y.append(obs)
        previous=float(ACTIONS[i])
        op_stop=None
        closed=None
        if q is not None:
            doses[i]+=1
            q.bet.update(score(preds[0][i],preds[1][i],obs,CAP))
            if q.bet.decision:
                op_stop="evidence"
                winner = q.pair[1 if q.bet.decision==1 else 0]
                current=winner.copy()
                monitoring_started=t+1
                monitor_index+=1
                monitor=[0.,0.]
                checkpoints.append({"at":t,"reason":"relative_assignment","beta":current.tolist()})
            elif t in changes and t-q.first>=16:
                op_stop="internal_boundary"
            elif q.bet.n>=HORIZON:
                op_stop="budget"
            elif t==env.n-1:
                op_stop="life_end"
            if op_stop:
                closed=(q,t,op_stop,doses)
                q=None
                next_open=t+16
        if current is not None and monitor and t>=monitoring_started:
            verdict_level=math.log(2*monitor_index*(monitor_index+1)/ALPHA)
            centered=(float(predict(current,all_x[i]))-obs)**2/4-RISK_LIMIT
            monitor[0]+=math.log1p(16*centered)
            monitor[1]+=math.log1p(.95*(-centered))
            if monitor[0]>=verdict_level:
                backup=current.copy()
                current=None
                counter=t+1
                monitor=[]
                events.append({"at":t,"event":"withdraw","log_e":verdict_level,"saved":backup.tolist()})
            elif monitor[1]>=verdict_level and arm=="StopOnWin":
                monitor=[]
                terminated=True
                events.append({"at":t,"event":"positive_stop"})
            elif monitor[1]>=verdict_level and not terminated:
                terminated=True
                events.append({"at":t,"event":"positive_continues"})
                # Poor future risk need not undo all history; restart with a new spent error budget.
                monitor_index+=1
                monitor=[0.,-1.e6]
        life_cpu+=time.process_time()-tick
        if closed is not None:
            finish(env,*closed,questions)
        if t%8==0:
            f=basis(env.panel_sensor,env.panel)
            selected=theta if current is None else current
            z=predict(selected,f)
            witnesses=[float(np.mean((z-env.law(t,env.panel_sensor,env.panel))**2)),
                       float(np.mean((z-env.law(0,env.panel_sensor,env.panel))**2))]
            records.append((t,s,i,obs,current_pred,*witnesses))
        else:
            records.append((t,s,i,obs,current_pred,-1.,-1.))
    f=basis(env.panel_sensor,env.panel)
    old_mu=env.law(0,env.panel_sensor,env.panel)
    saved_loss=None if backup is None else float(np.mean((predict(backup,f)-old_mu)**2))
    original_loss=None if first_assignment is None else float(np.mean((predict(first_assignment,f)-old_mu)**2))
    isolated={p:isolated_stop(env,starts[0][0],p,starts[0][1]) for p in ("Disagreement","Random","Fixed")} if starts and arm=="Early" else {}
    return {"questions":questions,"cpu":life_cpu,"events":events,"history":checkpoints,
            "alarms":changes,"original_witness":original_loss,"retained_witness":saved_loss,
            "isolated_actual_stop":isolated,"unique_life_observations":env.n},np.asarray(records)


def job(payload):
    family,root,folder=payload
    env=World(family,root)
    records={}
    raw={"true_changes_evaluator_only":np.array(env.changes)}
    for arm in SPEC["inquiry"]["arms"]:
        records[arm],raw[arm]=life(env,arm)
    path=folder/f"{family}__{root}.npz"
    np.savez_compressed(path,**raw)
    dump(path.with_suffix(".json"),{"family":family,"root":root,"checkpoint_sha256":sha(path),"arms":records})
    return path.stem


def main():
    out=run_dir(sys.argv[1],"inquiry",[])
    jobs=[(f,r,out) for f in SPEC["inquiry"]["worlds"] for r in roots("inquiry")]
    done, errors=[],[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for payload, fut in zip(jobs,[pool.submit(job,p) for p in jobs]):
            try:
                done.append(fut.result())
            except Exception as exc:
                errors.append({"family":payload[0],"root":payload[1],"error":repr(exc)})
    dump(out/"completion.json",{"done":done,"errors":errors})
    if errors:
        raise RuntimeError(errors[:3])
    print(out.name,len(done),flush=True)


if __name__=="__main__":
    main()
