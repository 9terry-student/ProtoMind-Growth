"""Standalone research figure; dots show the three frozen-model replication units."""
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from track_b_v08.experiment import ROOT,CONDITIONS

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['development','confirmation'],default='confirmation');args=p.parse_args()
    data=json.loads((ROOT/f'results/v08_{args.stage}_analysis.json').read_text(encoding='utf-8'))
    stage_name='독립 확인' if args.stage=='confirmation' else '개발'
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':11})
    fig,axes=plt.subplots(1,3,figsize=(16,6.8),sharey=True)
    y=np.arange(len(CONDITIONS));colors=['#777777' if c in ('D','I') else '#3179A5' if c.startswith('N_') else '#7564A8' if c in ('G_CL','A_CL','I_CL') else '#B96B2A' for c in CONDITIONS]
    for axis,key,title,scale in ((axes[0],'goal_success_rate','전체 목표 성공률',100),
                                  (axes[1],'reachable_goal_success_rate','도달 가능한 목표의 성공률',100),
                                  (axes[2],'oracle_planning_loss','oracle 대비 계획 손실',1)):
        values=[data['overall'][c][key]*scale for c in CONDITIONS]
        axis.barh(y,values,color=colors,alpha=.8,height=.66)
        for seed,offset in zip(range(3),(-.12,0,.12)):
            points=[data['per_seed'][c][str(seed)][key]*scale for c in CONDITIONS]
            axis.scatter(points,y+offset,color='#202020',s=12,zorder=3)
        axis.set_title(title,pad=14,fontweight='bold')
        axis.grid(axis='x',alpha=.2);axis.set_axisbelow(True)
        axis.set_xlabel('%' if scale==100 else '최종 절대 오차 - oracle 최소 오차')
        for spine in ('top','right'):axis.spines[spine].set_visible(False)
        if scale==100:axis.set_xlim(0,100)
    first=data['overall']['D'];ceiling=100*first['reachable']/first['episodes']
    axes[0].axvline(ceiling,ls='--',lw=1.2,color='#A32B30',label=f'전체 합산 상한 {ceiling:.1f}%')
    axes[0].legend(loc='lower right',fontsize=9)
    axes[0].set_yticks(y,CONDITIONS);axes[0].invert_yaxis()
    fig.suptitle(f'ProtoMind v0.8 {stage_name}: 동일한 환경 행동 예산의 11개 조건',fontsize=16,fontweight='bold',y=.99)
    fig.text(.5,.015,'조건당 792개 목표 / 3개 보존 모델 · 검은 점은 모델 시드별 값 · 전체 성공률에는 도달 불가능한 목표가 포함됨',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.05,1,.95))
    file=ROOT/f'docs/v08_{args.stage}_metrics.png';fig.savefig(file,dpi=180,bbox_inches='tight');print(file)

if __name__=='__main__':main()
