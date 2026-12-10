"""Create report figures from the frozen full-test metrics shipped with the app."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT/'public/model/hw4_report.json'
OUT = ROOT/'output/hw4'
OUT.mkdir(parents=True, exist_ok=True)
report = json.loads(REPORT.read_text())
rows = report['comparison']
labels = {'mlp':'MLP', 'cnn_dilated_position':'Final CNN', 'gru':'GRU', 'transformer':'Tiny\nTransformer'}
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11, 'axes.spines.top':False,
                     'axes.spines.right':False, 'axes.edgecolor':'#AAB6C2', 'text.color':'#243447',
                     'axes.labelcolor':'#243447', 'xtick.color':'#243447', 'ytick.color':'#526272',
                     'pdf.fonttype':42, 'ps.fonttype':42, 'savefig.facecolor':'white'})
fig, (ax, ap) = plt.subplots(1, 2, figsize=(13.5, 5.7), gridspec_kw={'width_ratios':[1.7,1]})
x = np.arange(len(rows))
ax.axvspan(.55, 1.45, color='#EAF5F2', zorder=0)
for offset, (key, title, color) in enumerate([('precision','Precision','#4C78A8'), ('recall','Recall','#E6A23C'), ('f1','F1','#269D8D')]):
    values = [row[key]*100 for row in rows]
    bars = ax.bar(x+(offset-1)*.24, values, width=.22, label=title, color=color, zorder=3)
    ax.bar_label(bars, labels=[f'{v:.2f}' for v in values], padding=4, fontsize=8.6)
ax.set_xticks(x, [labels[row['model']] for row in rows])
ax.set_ylim(0,110)
ax.set_yticks(np.arange(0,101,20))
ax.set_ylabel('Score (%)')
ax.set_title('(a) Precision, recall and F1', loc='left', pad=45, fontweight='bold')
ax.legend(loc='lower left', bbox_to_anchor=(0,1.01), ncol=3, frameon=False, borderaxespad=0)
ax.grid(axis='y', color='#E8EDF1', zorder=0)
ax.set_axisbelow(True)
ax.tick_params(axis='x', length=0, pad=10)
colors = ['#269D8D' if row['model']=='cnn_dilated_position' else '#8DA9C4' for row in rows]
values = [row['averagePrecision'] for row in rows]
bars = ap.bar(x, values, width=.60, color=colors, zorder=3)
ap.bar_label(bars, labels=[f'{v:.4f}' for v in values], padding=5, fontsize=10)
ap.set_xticks(x, [labels[row['model']] for row in rows])
ap.set_ylim(0,1.08)
ap.set_yticks(np.arange(0,1.01,.2))
ap.set_ylabel('Average precision (AP)')
ap.set_title('(b) Average precision', loc='left', pad=45, fontweight='bold')
ap.grid(axis='y', color='#E8EDF1', zorder=0)
ap.set_axisbelow(True)
ap.tick_params(axis='x', length=0, pad=10)
for axis in [ax,ap]:
    axis.get_xticklabels()[1].set_fontweight('bold')
fig.suptitle('Cardiac activation prediction: four-model comparison', x=.07, ha='left', fontsize=17, fontweight='bold')
fig.text(.07,.075,'Full case_0006 test: 11,000 points · 418,000 windows · 2.49% positive · seed 7400', fontsize=10, color='#526272')
fig.text(.07,.035,'Precision / recall / F1 use threshold 0.5. AP summarizes the precision–recall curve across thresholds.', fontsize=9.5, color='#526272')
fig.subplots_adjust(left=.07, right=.985, bottom=.23, top=.76, wspace=.28)
for extension in ['png','pdf']:
    path=OUT/f'hw4_model_comparison.{extension}'
    fig.savefig(path,dpi=300)
    print(path)
plt.close(fig)
