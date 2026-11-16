"""Publication-style standalone charts for ProtoMind v0.10; model dots, not episode error bars."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    a = p.parse_args()
    out = Path(a.out)
    data = json.loads((out / 'analysis.json').read_text())
    rows = data['rows']
    agg = data['aggregate']
    order = [
        'fixed', 'neural', 'neural_small', 'static',
        'v09_growth', 'v09_all_pairs', 'v09_no_gate',
        'growth', 'all_pairs', 'no_gate', 'no_preserve',
        'no_cond_fit', 'no_chain_rollout', 'no_relations', 'no_plan_use',
    ]
    order = [c for c in order if c in agg]
    plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False, 'font.size': 9.5})
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 7.2), sharey=True)
    specs = [
        ('zero_shot_multi_comp_success', '미경험 조합(Zero-Shot) 성공률 ↑', 100),
        ('learned_multi_comp_success', 'AB 학습 후 조합 성공률 ↑', 100),
        ('new_goal_success', '새 환경 전체 목표 성공률 ↑', 100),
        ('new_prediction_mse', '새 환경 전체 예측 MSE ↓', 1),
    ]
    for ax, (key, title, scale) in zip(axes, specs):
        values = [agg[c][key]['mean'] * scale for c in order]
        colors = [
            '#c07632' if c == 'growth' else
            '#2e6f95' if c in ('all_pairs', 'no_gate') else
            '#60829c' if c.startswith('v09_') else
            '#8d959a'
            for c in order
        ]
        ax.barh(np.arange(len(order)), values, color=colors, alpha=.78, height=.68)
        for model in sorted({r['model'] for r in rows}):
            dots = [next(r for r in rows if r['model'] == model and r['condition'] == c)['metrics'][key] * scale for c in order]
            ax.scatter(dots, np.arange(len(order)) + (model - 2) * .08, s=16, color='#1d2630', marker='D' if model >= 3 else 'o', zorder=3)
        ax.set_title(title, fontweight='bold', pad=12)
        ax.axvline(0, color='#444444', linewidth=.7)
        ax.grid(axis='x', alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xlabel('%' if scale == 100 else 'MSE')
        if scale == 100:
            ax.set_xlim(0, 105)
    axes[0].set_yticks(np.arange(len(order)), order)
    axes[0].invert_yaxis()
    fig.suptitle('ProtoMind v0.10 독립 확인 — 미경험 조합 추론 및 지속적 학습 결과', fontsize=15, fontweight='bold')
    fig.text(.5, .02, '점: 독립 기반 모델(0·1·2), 마름모: 새로 학습한 기반 모델(3·4). 막대: 모델 평균. 에피소드 단위 유의성 추정 없음.', ha='center', fontsize=9.5)
    fig.tight_layout(rect=(0, .05, 1, .94))
    dest = Path('docs/v10_confirmation_metrics')
    fig.savefig(dest.with_suffix('.png'), dpi=160)
    fig.savefig(dest.with_suffix('.svg'))
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for f in sorted((out / 'runs').glob('m?_growth.json')):
        r = json.loads(f.read_text())
        m = r['lock']['model']
        axes[0].plot([s['step'] for s in r['knowledge']], [s['parameters'] for s in r['knowledge']], marker='o', label=f'model {m}')
        curve = np.asarray([c['mse'] for c in r['curves']])
        axes[1].plot(np.arange(3, len(curve)), np.convolve(curve, np.ones(4) / 4, 'valid'), alpha=.8, label=f'model {m}')
    for ax in axes:
        for step in (8, 24, 40, 56, 72, 88):
            ax.axvline(step, color='#a6a6a6', alpha=.5, linewidth=.7)
        ax.set_xlabel('누적 학습 에피소드 (에피소드당 실제 행동 12회)')
        ax.grid(alpha=.18)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('실제로 배정된 추가 파라미터')
    axes[0].set_title('v0.10 성장 조건의 구조 크기')
    axes[0].axhline(3426, color='#444', linestyle='--', linewidth=.8, label='capacity ceiling')
    axes[1].set_title('갱신 전 실제 관측 오차')
    axes[1].set_ylabel('4에피소드 이동 평균 MSE')
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    dest = Path('docs/v10_growth_curves')
    fig.savefig(dest.with_suffix('.png'), dpi=160)
    fig.savefig(dest.with_suffix('.svg'))
    plt.close(fig)
    print('Saved two v0.10 PNG and SVG figures')


if __name__ == '__main__':
    main()
