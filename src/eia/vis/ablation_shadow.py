import matplotlib.pyplot as plt
import numpy as np

values = [0.623, 0.719, 0.745, 0.759, 0.604, 0.618]
x = np.arange(len(values))
labels = [
    '1 Shadow (Mixed)',
    '3 Shadows (Mixed)',
    '5 Shadows (Mixed)',
    '7 Shadows (Mixed)',
    '7 Shadows (Joint, 0.2)',
    '7 Shadows (Joint, Linear)'
]
colors = ['skyblue'] * 4 + ['gray'] * 2

plt.figure(figsize=(6, 5))
plt.bar(x, values, color=colors)

plt.xticks(x, labels, rotation=45, ha='right', fontsize=14)

plt.ylabel('Average ASR', fontsize=15)
plt.yticks(fontsize=14)

plt.tight_layout()
# plt.show()
plt.savefig('9-ablation-shadow.pdf', dpi=300, bbox_inches='tight')