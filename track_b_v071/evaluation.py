"""Independent evaluator: relation decision delay, later goals and common MSE.

Regime labels and heldout episodes never enter the probe or monitor.
"""
import numpy as np
from track_b_v05.core import Edge,rows_for
from track_b_v05.environment import collect
from track_b_v06.monitor import evaluate_edge_on_samples

_COMMON={}


def relation_truth(stats):
    if stats['rows']<8 or stats['episodes']<4 or stats['gain'] is None:
        return 'ambiguous'
    margin=max(.0005,1.28*float(stats['uncertainty'] or 0.))
    return 'beneficial' if stats['gain']>margin else 'harmful' if stats['gain'] < -margin else 'ambiguous'


def correct_decision(truth,snapshot,original_token,current_stats):
    use_good=relation_truth(current_stats)=='beneficial'
    if truth=='beneficial':return snapshot['status']=='ACTIVE' and use_good
    if truth=='harmful':return (snapshot['status'] in ('SUSPENDED','PENDING_REVALIDATION') or
        (snapshot['status']=='ACTIVE' and tuple(snapshot['active_token'])!=tuple(original_token) and use_good))
    return False


def evaluate(loop,result,schedule,seed_index):
    catalogue={tuple(map(int,k.split(':'))):Edge(**v) for k,v in result['mechanism']['edge_catalog'].items()}
    originals={e.identity:e for e in loop.approved_edges}
    samples={}
    for kind,_ in schedule:
        key=(seed_index,loop.seed,kind)
        if key not in _COMMON:
            eps=tuple(collect(kind,loop.seed+190000,f'v071_common/{loop.seed}/{kind}',64))
            _COMMON[key]=loop.base_predictor.samples(eps)
        samples[kind]=_COMMON[key]
    risks={}
    def risk(kind,token):
        key=(kind,tuple(token))
        if key not in risks:
            edge=catalogue[tuple(token)]
            risks[key]=evaluate_edge_on_samples(edge,samples[kind])
        return risks[key]
    decisions=[];classification=[];followups=[]
    cursor=0
    for phase,(kind,count) in enumerate(schedule):
        logs=result['episode_logs'][cursor:cursor+count]
        warmup_steps=16*12
        for ident,original in originals.items():
            truth=relation_truth(risk(kind,original.token))
            if truth=='ambiguous':continue
            correct=[];eligible=[]
            for log in logs:
                snap=log['relation_snapshot'][str(ident)]
                recent=[]
                for identity in snap['evidence_episodes']:
                    tail=identity.rsplit('/',1)[-1]
                    if tail.startswith('ep') and tail[2:].isdigit():recent.append(int(tail[2:]))
                fresh=(snap['last_validated_step']>=warmup_steps+(cursor+1)*12
                       and any(e>=cursor for e in recent))
                current=risk(kind,snap['active_token'])
                verdict=correct_decision(truth,snap,original.token,current)
                eligible.append(fresh);correct.append(bool(verdict))
            # Fixed two-episode persistence, independent of validation frequency.
            resolved=next((i for i in range(len(logs)-1) if eligible[i] and correct[i] and correct[i+1]),None)
            initial=result['mechanism']['initial_relation_snapshot'][str(ident)]
            warmup_correct=(phase==0 and correct_decision(truth,initial,original.token,risk(kind,initial['active_token']))
                            and len(correct)>=2 and correct[0] and correct[1])
            is_resolved=warmup_correct or resolved is not None
            cap=(count+(16 if phase==0 else 0))*12
            delay=192 if warmup_correct else ((resolved+1+(16 if phase==0 else 0))*12 if resolved is not None else cap)
            decisions.append(dict(phase=phase,regime=kind,relation=ident,truth=truth,
                resolved=is_resolved,experience_steps=delay,
                right_censored=not is_resolved,phase_experience_budget=cap,
                decision_during_warmup=bool(warmup_correct),
                phase_start_episode=cursor,first_correct_episode=-1 if warmup_correct else cursor+resolved if resolved is not None else None))
        # Fixed, shared next-eight-goal window. First phase episode is excluded:
        # its continuation has no path to its own already-scored goal.
        later=logs[1:9]
        followups.append(dict(phase=phase,regime=kind,episodes=len(later),
                             successes=sum(int(x['goal_success']) for x in later),
                             mean_goal_error=float(np.mean([x['final_goal_error'] for x in later]))))
        final=logs[-1]['hypotheses']
        for key,state in final.items():
            ident=int(key);original=originals[ident]
            original_stats=risk(kind,original.token)
            if original_stats['rows']<8 or original_stats['episodes']<4:continue
            losses={'null':original_stats['before'],'original':original_stats['after']}
            if 'revision' in state['labels'] and state['revision_token'] is not None:
                fingerprint=state['revision_fingerprint']
                revision=Edge(**result['mechanism']['hypothesis_catalog'][fingerprint])
                cache_key=(kind,fingerprint)
                if cache_key not in risks:risks[cache_key]=evaluate_edge_on_samples(revision,samples[kind])
                losses['revision']=risks[cache_key]['after']
            ordered=sorted(losses,key=lambda name:losses[name])
            if len(ordered)<2 or losses[ordered[1]]-losses[ordered[0]]<=.0005:continue
            guess=state['labels'][int(np.argmax(state['p']))]
            classification.append(dict(phase=phase,relation=ident,guess=guess,
                heldout_best=ordered[0],correct=guess==ordered[0],posterior_max=max(state['p']),
                heldout_losses=losses))
        cursor+=count
    primary=[x for x in decisions if x['phase']>0] if len(schedule)>1 else decisions
    later=[x for x in followups if x['phase']>0] if len(schedule)>1 else followups
    final_samples=samples[schedule[-1][0]]
    predictions=loop.controller.predictor.predict(final_samples.x,final_samples.a,final_samples.source)[0]
    m=result['metrics']
    m.update(relation_decision_steps=float(np.mean([x['experience_steps'] for x in primary])) if primary else None,
        relation_decision_resolved_rate=float(np.mean([x['resolved'] for x in primary])) if primary else None,
        relation_decision_cases=len(primary),relation_decision_censored=sum(x['right_censored'] for x in primary),
        followup_goal_success_rate=sum(x['successes'] for x in later)/sum(x['episodes'] for x in later),
        followup_goal_error=float(np.mean([x['mean_goal_error'] for x in later])),
        hypothesis_accuracy=float(np.mean([x['correct'] for x in classification])) if classification else None,
        hypothesis_cases=len(classification),
        common_final_mse=float(np.square(predictions-final_samples.y).mean()))
    result['independent_evaluation']=dict(common_seed=loop.seed+190000,common_episodes=64,
        relation_decisions=decisions,hypothesis_classification=classification,followup_windows=followups,
        semantics='Predictive relation utility, not physical causal truth. Decision needs post-phase evidence and two-episode persistence; failures are right-censored at phase budget.')
    return result
