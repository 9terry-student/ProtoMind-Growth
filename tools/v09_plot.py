"""Publication-style standalone charts; model dots, not episode error bars."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out)
    data=json.loads((out/'analysis.json').read_text());rows=data['rows'];agg=data['aggregate']
    order=['fixed','neural','neural_small','static','growth','all_pairs','no_replay','no_gate','no_relations','no_plan_use']
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':10})
    fig,axes=plt.subplots(1,3,figsize=(15,6.5),sharey=True)
    for ax,key,title,scale in zip(axes,['new_goal_success','new_prediction_mse','old_forgetting_after'],
        ['새 환경 목표 성공률 ↑','새 환경 전체 예측 MSE ↓','복귀 후 기존 지식 MSE 변화 ↓'],[100,1,1]):
        values=[agg[c][key]['mean']*scale for c in order]
        colors=['#c07632' if c=='growth' else '#4b728c' if c in ('static','all_pairs') else '#90969a' for c in order]
        ax.barh(np.arange(len(order)),values,color=colors,alpha=.75,height=.68)
        for model in sorted({r['model'] for r in rows}):
            dots=[next(r for r in rows if r['model']==model and r['condition']==c)['metrics'][key]*scale for c in order]
            ax.scatter(dots,np.arange(len(order))+(model-2)*.08,s=16,color='#1d2630',marker='D' if model>=3 else 'o',zorder=3)
        ax.set_title(title,fontweight='bold',pad=14);ax.axvline(0,color='#444444',linewidth=.7)
        ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
        ax.set_xlabel('%' if scale==100 else 'MSE')
    axes[0].set_yticks(np.arange(len(order)),order);axes[0].invert_yaxis();axes[0].set_xlim(0,100)
    fig.suptitle('ProtoMind v0.9 독립 확인 — 기반 모델별 결과',fontsize=16,fontweight='bold')
    fig.text(.5,.025,'점: 독립 기반 모델, 마름모: 새로 학습한 기반 모델. 막대: 모델 평균. 에피소드 단위 유의성 추정 없음.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.06,1,.94));dest=Path('docs/v09_confirmation_metrics')
    fig.savefig(dest.with_suffix('.png'),dpi=160);fig.savefig(dest.with_suffix('.svg'));plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    for f in sorted((out/'runs').glob('*_growth.json')):
        r=json.loads(f.read_text());m=r['lock']['model']
        axes[0].plot([s['step'] for s in r['knowledge']],[s['parameters'] for s in r['knowledge']],marker='o',label=f'model {m}')
        curve=np.asarray([c['mse'] for c in r['curves']]);axes[1].plot(np.arange(3,len(curve)),np.convolve(curve,np.ones(4)/4,'valid'),alpha=.8,label=f'model {m}')
    for ax in axes:
        for step in (8,24,40,56,72,88):ax.axvline(step,color='#a6a6a6',alpha=.5,linewidth=.7)
        ax.set_xlabel('누적 학습 에피소드 (에피소드당 실제 행동 12회)');ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('실제로 배정된 추가 파라미터');axes[0].set_title('성장 조건의 구조 크기');axes[0].axhline(3426,color='#444',linestyle='--',linewidth=.8,label='capacity ceiling')
    axes[1].set_title('갱신 전 실제 관측 오차');axes[1].set_ylabel('4에피소드 이동 평균 MSE');axes[0].legend(fontsize=8)
    fig.tight_layout();dest=Path('docs/v09_growth_curves');fig.savefig(dest.with_suffix('.png'),dpi=160);fig.savefig(dest.with_suffix('.svg'));plt.close(fig)
    print('Saved two PNG and SVG figures')

if __name__=='__main__':main()
