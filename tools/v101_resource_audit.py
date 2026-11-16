"""Measure actual checkpoint resources, including fields absent in legacy budgets.

Reporting audit only: no model, policy, task, seed or success criterion changes.
"""
import json
import pickle
from pathlib import Path
import numpy as np
import torch
from track_b_origin.persistence import write_json
from track_b_v101.experiment import ROOT, restore


def main():
    torch.set_num_threads(1)
    directory=ROOT/'results/v101_confirmation'
    rows=[]
    for p in sorted((directory/'runs').glob('*.json')):
        data=json.loads(p.read_text())
        state=restore(directory/'checkpoints'/f'{p.stem}.pt')
        learner=state['learner']
        aux=getattr(learner,'sgd_head',None)
        rows.append(dict(seed=data['lock']['seed'],condition=data['lock']['condition'],
                         residual_parameters=sum(p.numel() for p in learner.net.parameters()),
                         auxiliary_parameters=sum(p.numel() for p in aux.parameters()) if aux is not None else 0,
                         inherited_backbone_parameters=sum(p.numel() for p in learner.base.model.net.parameters()),
                         node_lut_scalars=int(learner.node_lut.size),
                         node_bank_scalars=sum(v.size for v in learner.node_bank_x.values())+sum(v.size for v in learner.node_bank_r.values()),
                         serialized_learner_bytes=len(pickle.dumps(learner,protocol=5)),
                         checkpoint_bytes=(directory/'checkpoints'/f'{p.stem}.pt').stat().st_size,
                         inherited_cells=len(learner.cells),inherited_edges=len(learner.base.edges),
                         base_prediction_budget=learner.base.budget()))
    summary=[]
    for c in sorted({r['condition'] for r in rows}):
        selected=[r for r in rows if r['condition']==c]
        summary.append(dict(condition=c,**{k:float(np.mean([r[k] for r in selected])) for k in selected[0] if k not in ('seed','condition','base_prediction_budget')}))
    result=dict(rows=rows,summary=summary,
                correction='Legacy v10 budget omits auxiliary/LUT/bank fields; missing fields in original analysis default to0 and do not mean actual zero allocation. These measurements correct reporting only.',
                allocation_caveat='all_pairs reserves25 pair blocks but estimates20 nonself candidates. Excluding five unused self blocks reduces the candidate-only residual ceiling from3426 to2856; same correction applies to its auxiliary head.',
                frozen_performance_results_unchanged=True)
    write_json(directory/'resource_audit.json',result)
    report=ROOT/'docs/TRACK_B_V0_10_1_REPORT_KO.md'
    if report.exists():
        text=report.read_text(encoding='utf-8')
        before,section=text.split('## 구조 성장의 독립 기여와 비용',1)
        cost,after=section.split('## 지식 유지와 실패 분석',1)
        legacy=next(r for r in summary if r['condition']=='v10_growth')
        costlines=cost.splitlines()
        for i,line in enumerate(costlines):
            if line.startswith('| 기존 v0.10 |'):
                fields=line.split('|')
                fields[3]=f" {legacy['auxiliary_parameters']:.0f} "
                fields[4]=f" {legacy['node_lut_scalars']:.0f} "
                fields[5]=f" {legacy['node_bank_scalars']:.0f} "
                costlines[i]='|'.join(fields)
        cost='\n'.join(costlines)+'\n\n기존 v0.10의 예산 JSON에 없던 보조 헤드·LUT·은행 필드를 체크포인트 실측으로 보완했다. 누락값0을 실제 비용0으로 해석하지 않는다. 실측 원본은 resource_audit.json이다. 사전배정의 nonself 후보만 비교하면 잔차 상한은2,856이고, 실제3,426 중570은 학습하지 않는 self 슬롯 예약이다. 보조 헤드에도 같은 보정이 필요하다.\n\n'
        text=before+'## 구조 성장의 독립 기여와 비용'+cost+'## 지식 유지와 실패 분석'+after
        text+='\n## 동결 정책의 해석 점검\n\n'+(ROOT/'docs/v101_protocol_audit_KO.md').read_text(encoding='utf-8').split('\n',1)[1]
        report.write_text(text,encoding='utf-8')
    print(json.dumps(dict(runs=len(rows),resource_audit_written=True,frozen_performance_results_unchanged=True)))


if __name__=='__main__':
    main()
