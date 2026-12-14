import matplotlib.pyplot as plt
import numpy as np

values = [0.344, 0.402, 0.425, 0.449, 0.469, 0.502, 0.545, 0.735]
x = np.arange(len(values))
labels = [
    '0',
    '50',
    '100',
    '200',
    '500',
    '1000',
    '1821',
    '1821+target',
]

plt.figure(figsize=(7, 5))
bars = plt.bar(x, values, color='skyblue', linewidth=0.5)

# Add value labels on top of each bar
for bar, v in zip(bars, values):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
             f'{v:.3f}', ha='center', va='bottom', fontsize=10)

plt.xticks(x, labels, rotation=45, ha='right', fontsize=12)
plt.xlabel('# Unlabeled Samples', fontsize=12)
plt.ylabel('Top-1 ASR', fontsize=12)
plt.ylim(0, max(values) * 1.15)

plt.tight_layout()
plt.savefig('11-ablation-unlabeled.pdf', dpi=300, bbox_inches='tight')