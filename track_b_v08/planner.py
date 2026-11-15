"""Numeric goal planner. No simulator, regime, oracle or evaluation imports."""
from copy import deepcopy
import numpy as np
from track_b_origin.representation import advance
from track_b_v05.core import effect, rows_for


def rollout(predictor,start,sequences,source=-1):
    """Unlike the legacy rollout, retain the actually routed previous cell on replans."""
    sequences=np.asarray(sequences,dtype=np.int64)
    history=np.repeat(start[None],len(sequences),axis=0)
    prior=np.full(len(sequences),source,dtype=np.int64)
    means=[];nodes=[];edges=[]
    for actions in sequences.T:
        pred,prior,used=predictor.predict(history,actions,prior)
        means.append(pred);nodes.append(prior);edges.append(used)
        history=advance(history,actions,pred)
    return np.stack(means,1),np.stack(nodes,1),np.stack(edges,1)


class GoalPlanner:
    def __init__(self,controller,bank,mode='hard',particles=12):
        if mode not in ('hard','ensemble','mean'):raise ValueError(mode)
        self.controller=controller;self.bank=bank;self.mode=mode;self.particles=int(particles)
        self.total_rows=0;self.total_calls=0;self.logs=[]

    def begin_episode(self):self.logs=[]

    def hypotheses(self):
        result=[]
        for column,(ident,rec) in enumerate(sorted(self.bank.monitor.records.items())):
            _,models=self.bank.models(ident)
            p=np.asarray(self.bank.states[ident]['p'],dtype=float)
            # Deterministic stratified joint scenarios, fixed across the whole rollout.
            # Different irrational offsets avoid identical draws for every relation.
            q=((np.arange(self.particles)+.5)/self.particles+column*.6180339887498949)%1.
            indices=np.minimum(np.searchsorted(np.cumsum(p),q),len(p)-1)
            result.append((rec,models,p,indices))
        return result

    def uncertain_rollout(self,start,sequences,source):
        sequences=np.asarray(sequences,dtype=np.int64)
        count=len(sequences);n=self.particles if self.mode=='ensemble' else 1
        actions=np.tile(sequences,(n,1))
        particle=np.repeat(np.arange(n),count)
        history=np.repeat(start[None],n*count,axis=0)
        prior=np.full(n*count,source,dtype=np.int64)
        hypotheses=self.hypotheses()
        means=[];nodes=[]
        for a in actions.T:
            _,pred,target=self.controller.node_predictor.nodes(history,a)
            for rec,models,p,indices in hypotheses:
                take=rows_for(prior,target,rec.pair)
                if not take.any():continue
                if self.mode=='mean':
                    for weight,edge in zip(p,models):
                        if edge is not None:pred[take]+=weight*effect(history[take],edge)
                else:
                    selected=indices[particle]
                    for i,edge in enumerate(models):
                        mask=take&(selected==i)
                        if edge is not None and mask.any():pred[mask]+=effect(history[mask],edge)
            means.append(pred.copy());nodes.append(target)
            history=advance(history,a,pred);prior=target
        return np.stack(means,1).reshape(n,count,len(sequences[0]),-1),np.stack(nodes,1).reshape(n,count,-1)

    def plan(self,start,sequences,axis,goal,source=-1):
        sequences=np.asarray(sequences,dtype=np.int64)
        if self.mode=='hard':
            roll,nodes,edges=rollout(self.controller.rollout_predictor,start,sequences,source)
            samples=roll[None]
        else:
            samples,all_nodes=self.uncertain_rollout(start,sequences,source)
            roll=samples.mean(0);nodes=all_nodes[0];edges=np.full(nodes.shape,-1)
        losses=np.abs(samples[:,:,-1,axis]-goal)
        scores=losses.mean(0)
        index=int(np.argmin(scores));selected=sequences[index]
        # Diagnostic comparisons are kept separate from decision model-row counts.
        node=rollout(self.controller.node_predictor,start,sequences,source)[0]
        fixed=rollout(self.controller.fixed_graph_predictor,start,sequences,source)[0]
        ni=int(np.argmin(np.abs(node[:,-1,axis]-goal)))
        fi=int(np.argmin(np.abs(fixed[:,-1,axis]-goal)))
        n=len(samples)
        rows=n*len(sequences)*len(selected)
        self.total_rows+=rows;self.total_calls+=1
        self.logs.append(dict(source=int(source),remaining=len(selected),candidate_count=len(sequences),
            particles=n,prediction_rows=rows,comparison_rows=2*len(sequences)*len(selected),
            selected_index=index,actions=selected.tolist(),score=float(scores[index]),
            solver_gap=float(scores[index]-scores.min()),
            predicted_terminal=samples[:,index,-1,axis].tolist(),
            predicted_success_probability=float(np.mean(losses[:,index]<=.24)),
            predicted_terminal_variance=float(np.var(samples[:,index,-1,axis])),
            node_actions=sequences[ni].tolist(),fixed_actions=sequences[fi].tolist()))
        chosen=tuple(int(a) for a in selected);nc=tuple(int(a) for a in sequences[ni]);fc=tuple(int(a) for a in sequences[fi])
        return dict(actions=chosen,predicted=roll[index],nodes=nodes[index],edges=edges[index],
            score=float(scores[index]),node_actions=nc,fixed_graph_actions=fc,
            changed_vs_node=chosen!=nc,changed_vs_fixed=chosen!=fc,
            first_action_changed_vs_node=chosen[0]!=nc[0],first_action_changed_vs_fixed=chosen[0]!=fc[0])

    def end_episode(self):return deepcopy(self.logs)
    def state_dict(self):return dict(mode=self.mode,particles=self.particles,total_rows=self.total_rows,total_calls=self.total_calls,logs=deepcopy(self.logs))
    def load_state_dict(self,state):
        if (state['mode'],state['particles'])!=(self.mode,self.particles):raise ValueError('Planner configuration mismatch')
        self.total_rows=state['total_rows'];self.total_calls=state['total_calls'];self.logs=deepcopy(state['logs'])
