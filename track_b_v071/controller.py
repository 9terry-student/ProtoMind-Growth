"""Outcome-grounded, cost-aware hypothesis information probes."""
from collections import Counter
from copy import deepcopy
from itertools import product
import numpy as np

from track_b_origin.environment import ACTIONS
from track_b_origin.representation import advance
from track_b_v05.core import support
from .information import expected_information_gain,entropy


class InformationProbe:
    def __init__(self,bank,seed,use_information=True,adaptive_budget=True,budget=4):
        self.bank=bank
        self.mode='information' if use_information else 'without_information_score'
        self.use_information=bool(use_information);self.adaptive_budget=bool(adaptive_budget)
        self.budget=int(budget);self.rng=np.random.default_rng(seed)
        self.logs=[];self.search_logs=[];self.budget_logs=[];self.queue=[];self.spent=0
        self.compute_rows=0;self.hits=Counter();self.episode=-1;self.episode_budget=0

    def begin_episode(self,index,monitor):
        self.episode=int(index);self.spent=0;self.queue=[]
        eligible=[ident for ident in monitor.records if not self.bank.stable(ident)]
        self.eligible=eligible
        self.episode_budget=min(self.budget,2*min(2,len(eligible))) if self.adaptive_budget else self.budget
        self.budget_logs.append(dict(episode=self.episode,cap=self.episode_budget,
            eligible_relations=eligible,stable_relations=[i for i in monitor.records if i not in eligible],
            adaptive=self.adaptive_budget))

    def select(self,history,step,remaining,default_action,controller):
        if self.spent>=self.episode_budget:
            return int(default_action),None
        if not self.queue:
            if remaining<2 or self.spent+2>self.episode_budget or not self.eligible:
                return int(default_action),None
            sequences=np.array(list(product(range(ACTIONS),repeat=2)),dtype=np.int64)
            roll,nodes,_=controller.node_predictor.rollout(history,sequences)
            self.compute_rows+=2*len(sequences)
            middle=advance(np.repeat(history[None],len(sequences),axis=0),sequences[:,0],roll[:,0])
            contributions=[];identifiers=[]
            for ident in self.eligible:
                rec=controller.monitor.records[ident]
                labels,means=self.bank.predictions(ident,middle)
                _,models=self.bank.models(ident)
                state=self.bank.states[ident]
                matches=(nodes[:,0]==rec.source_cell[0])&(nodes[:,1]==rec.target_cell[0])
                available=np.logical_or.reduce([support(middle,m) for m in models if m is not None])
                info=expected_information_gain(means,state['p'],state['noise'])
                value=info if self.use_information else np.full(len(sequences),.2)
                contributions.append(matches*available*value)
                identifiers.append(ident)
            matrix=np.stack(contributions,axis=1)
            # Two continuation slots plus the numerical model search have a cost.
            information=matrix.sum(axis=1)
            action_cost=.01*2
            compute_cost=.0001*(2*len(sequences))
            utility=information-action_cost-compute_cost
            choice=int(np.argmax(utility))
            record=dict(episode=self.episode,step=int(step),max_information_nats=float(information.max()),
                        action_cost=action_cost,compute_cost=compute_cost,net_utility=float(utility[choice]),
                        selected=bool(utility[choice]>0.),mode=self.mode)
            self.search_logs.append(record)
            if utility[choice]<=0.:
                return int(default_action),None
            target=identifiers[int(np.argmax(matrix[choice]))]
            self.queue=[(int(a),target,float(information[choice]),float(utility[choice])) for a in sequences[choice]]
        action,target,information,utility=self.queue.pop(0)
        self.spent+=1
        event=dict(episode=self.episode,step=int(step),action=action,fallback_action=int(default_action),
                   changed=action!=default_action,relation=target,predicted_utility=utility,
                   expected_information_nats=information if self.use_information else None,
                   mode=self.mode,outcome_received=False)
        self.logs.append(event)
        return action,event

    def observe(self,event,source,target,monitor,actual_outcome=None,experience_id=None,evidence=()):
        if event is None:
            return
        if actual_outcome is None:
            raise ValueError('A probe cannot be observed before its actual outcome')
        rec=monitor.records[event['relation']]
        match=(int(source),int(target))==rec.pair
        event.update(outcome_received=True,experience_id=experience_id,
                     predicted_route_match=bool(match),actual_outcome=np.asarray(actual_outcome).tolist(),
                     evidence_ids=[e['experience_id'] for e in evidence])
        if match:self.hits[event['relation']]+=1

    def state_dict(self):
        return deepcopy(dict(mode=self.mode,budget=self.budget,adaptive_budget=self.adaptive_budget,
            rng=self.rng.bit_generator.state,logs=self.logs,search_logs=self.search_logs,
            budget_logs=self.budget_logs,queue=self.queue,spent=self.spent,compute_rows=self.compute_rows,
            hits=dict(self.hits),episode=self.episode,episode_budget=self.episode_budget,eligible=self.eligible))

    def load_state_dict(self,state):
        if (state['mode'],state['budget'],state['adaptive_budget'])!=(self.mode,self.budget,self.adaptive_budget):
            raise ValueError('Probe configuration mismatch')
        self.rng.bit_generator.state=deepcopy(state['rng'])
        for key in ('logs','search_logs','budget_logs','queue','spent','compute_rows','episode','episode_budget','eligible'):
            setattr(self,key,deepcopy(state[key]))
        self.hits=Counter(state['hits'])
