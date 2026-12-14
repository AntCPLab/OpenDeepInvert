import matplotlib.pyplot as plt
import numpy as np

values = [0.793, 0.770, 0.759, 0.746, 0.737]
x = np.arange(len(values))
labels = [
    'Layer 0',
    'Layer 1',
    'Layer 2',
    'Layer 3',
    'Layer 4',
]

plt.figure(figsize=(6, 5))
plt.bar(x, values, color='orange', alpha=0.6)

plt.xticks(x, labels, rotation=45, ha='right', fontsize=14)

plt.ylabel('Average ASR', fontsize=15)
plt.yticks(fontsize=14)

plt.tight_layout()
# plt.show()
plt.savefig('10-ablation-target-layer.pdf', dpi=300, bbox_inches='tight')