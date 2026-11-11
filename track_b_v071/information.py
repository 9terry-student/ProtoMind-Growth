"""Numeric hypothesis discrimination; no simulator or evaluator dependencies."""
from copy import deepcopy
import hashlib
import numpy as np

from track_b_v05.core import effect


def posterior(prior, means, observation, variance, temperature=1.):
    logp=np.log(np.maximum(prior,1e-15)) - temperature*np.square(means-observation).sum(axis=-1)/(2.*variance)
    logp-=np.max(logp,axis=-1,keepdims=True)
    values=np.exp(logp)
    return values/values.sum(axis=-1,keepdims=True)


def entropy(probabilities):
    p=np.asarray(probabilities,dtype=np.float64)
    return -np.sum(p*np.log(np.maximum(p,1e-15)),axis=-1)


def expected_information_gain(means, prior, variance):
    """Approximate I(H;Y) via symmetric Gaussian cubature, in nats.

    means: [candidate, hypothesis, outcome_dimension]. The same observation
    noise is used under every hypothesis. Identical hypotheses give exactly 0.
    This is a finite quadrature approximation, not calibrated physical truth.
    """
    means=np.asarray(means,dtype=np.float64)
    p=np.asarray(prior,dtype=np.float64)
    dimensions=means.shape[-1]
    offsets=np.concatenate([np.eye(dimensions),-np.eye(dimensions)])*np.sqrt(dimensions*variance)
    information=np.zeros(len(means))
    for h,weight in enumerate(p):
        for offset in offsets:
            y=means[:,h]+offset
            post=posterior(p,means,y[:,None,:],variance)
            kl=np.sum(post*(np.log(np.maximum(post,1e-15))-np.log(np.maximum(p,1e-15))),axis=-1)
            information+=weight*kl/len(offsets)
    return np.clip(information,0.,float(entropy(p)))


class HypothesisEvidence:
    """Discounted, episode-tempered posterior for null/original/revision models."""
    def __init__(self,monitor):
        self.monitor=monitor
        self.states={}
        self.logs=[]
        self.episode=None
        self.alert_episodes={}
        self.catalogue={}
        for ident in monitor.records:
            self.states[ident]=dict(labels=['null','original'],p=[.5,.5],noise=.01,
                                    episodes=[],rows=0,revision_token=None,revision_fingerprint=None)

    def models(self,ident):
        rec=self.monitor.records[ident]
        revision=rec.candidate_edge
        if revision is None or revision.token==rec.original_edge.token:
            revision=rec.active_edge if rec.active_edge.token!=rec.original_edge.token else None
        labels=['null','original']
        models=[None,rec.original_edge]
        if revision is not None and revision.token!=rec.original_edge.token:
            labels.append('revision');models.append(revision)
        state=self.states[ident]
        token=list(revision.token) if len(models)==3 else None
        fingerprint=None
        if token is not None:
            weights=b''.join(np.asarray(v,dtype=np.float64).tobytes() for v in (revision.coefficients,revision.lower,revision.upper))
            fingerprint=f'{token[0]}:{token[1]}:'+hashlib.sha256(weights).hexdigest()
            self.catalogue[fingerprint]=deepcopy(revision)
        if labels!=state['labels'] or fingerprint!=state['revision_fingerprint']:
            old=dict(zip(state['labels'],state['p']))
            values=np.array([old.get(label,.15) for label in labels])
            if fingerprint!=state['revision_fingerprint'] and len(models)==3:
                values[-1]=.15
            state.update(labels=labels,p=(values/values.sum()).tolist(),revision_token=token,revision_fingerprint=fingerprint)
        return labels,models

    def begin_episode(self,identity):
        self.episode=str(identity)
        for ident,state in self.states.items():
            self.models(ident)
            p=np.asarray(state['p'])
            state['p']=(.98*p+.02/len(p)).tolist()

    def predictions(self,ident,histories):
        labels,models=self.models(ident)
        means=np.stack([np.zeros((len(histories),6)) if e is None else effect(histories,e)
                        for e in models],axis=1)
        return labels,means

    def stable(self,ident):
        state=self.states[ident]
        return (self.monitor.records[ident].status=='ACTIVE' and len(state['episodes'])>=6
                and max(state['p'])>=.95)

    def observe(self,history,base_prediction,actual,source,target,experience_id,episode_index):
        records=[]
        for ident,rec in sorted(self.monitor.records.items()):
            if (int(source),int(target))!=rec.pair:
                continue
            labels,predictions=self.predictions(ident,history[None])
            means=predictions[0]
            state=self.states[ident]
            prior=np.asarray(state['p'])
            residual=np.asarray(actual)-np.asarray(base_prediction)
            losses=np.square(means-residual).mean(axis=1)
            winner=int(np.argmax(prior));best=int(np.argmin(losses))
            surprise=(winner!=best and losses[winner]-losses[best]>max(.002,2.*state['noise']))
            if surprise:
                prior=.8*prior+.2/len(prior)
                self.alert_episodes.setdefault(ident,set()).add(int(episode_index))
            post=posterior(prior,means,residual,state['noise'],temperature=1./12.)
            before_entropy=float(entropy(prior));after_entropy=float(entropy(post))
            state['p']=post.tolist()
            state['noise']=float(np.clip(.95*state['noise']+.05*float(losses.min()),.002,.25))
            state['rows']+=1
            episode=experience_id.rsplit('/',1)[0]
            if episode not in state['episodes']:
                state['episodes'].append(episode)
            record=dict(experience_id=experience_id,episode=int(episode_index),relation=ident,
                labels=labels,prior=prior.tolist(),posterior=post.tolist(),losses=losses.tolist(),
                entropy_before=before_entropy,entropy_after=after_entropy,
                realized_entropy_change=before_entropy-after_entropy,
                pre_outcome_argmax=labels[winner],single_outcome_best=labels[best],surprise=bool(surprise),
                actual_outcome_received=True,predicted_source_cell=int(source),predicted_target_cell=int(target))
            self.logs.append(record);records.append(record)
        return records

    def early_reasons(self,last_validation_episode,current_episode):
        reasons=[]
        for ident,episodes in self.alert_episodes.items():
            fresh=[e for e in episodes if last_validation_episode<e<=current_episode]
            if len(fresh)>=2:
                reasons.append(dict(relation=ident,reason='two_episode_predictive_surprise',episodes=sorted(fresh)))
        for ident,state in self.states.items():
            if self.monitor.records[ident].status!='ACTIVE':
                fresh=[log['episode'] for log in self.logs if log['relation']==ident
                       and last_validation_episode<log['episode']<=current_episode]
                if len(set(fresh))>=2:
                    reasons.append(dict(relation=ident,reason='two_episode_revalidation_support',episodes=sorted(set(fresh))))
        return reasons

    def snapshot(self):
        for ident in self.states:self.models(ident)
        return deepcopy({i:{k:v for k,v in s.items() if k!='episodes'} |
                         {'episode_count':len(s['episodes'])} for i,s in self.states.items()})

    def state_dict(self):
        return deepcopy(dict(states=self.states,logs=self.logs,episode=self.episode,
                             catalogue=self.catalogue,
                             alert_episodes={k:sorted(v) for k,v in self.alert_episodes.items()}))

    def load_state_dict(self,state):
        self.states=deepcopy(state['states']);self.logs=deepcopy(state['logs']);self.episode=state['episode']
        self.catalogue=deepcopy(state['catalogue'])
        self.alert_episodes={int(k):set(v) for k,v in state['alert_episodes'].items()}
