import numpy as np
import matplotlib.pyplot as plt

params = ['emb.', r'$\epsilon=1$', r'$\epsilon=5$', r'$\epsilon=10$']
std_vals = [0.3042, 1.4078, 0.2816, 0.1408]
asr_vals = [0.3, 0.4, 0.4]

n = len(params)
width = 0.6
gap = 1

x_std = np.arange(n)
x_asr = x_std + n + gap

fig, ax1 = plt.subplots(figsize=(5, 4))

# left: std
ax1.bar(x_std, std_vals, width, color='#1f77b4', label='STD')
ax1.set_ylabel('Standard Deviation', color='#1f77b4')
ax1.tick_params(axis='y', labelcolor='#1f77b4')

# right: asr
x_asr = x_asr[:-1]
ax2 = ax1.twinx()
ax2.bar(x_asr, asr_vals, width, color='#ff7f0e', label='Top-5 ASR')
ax2.set_ylabel('Attack Success Rate', color='#ff7f0e')
ax2.tick_params(axis='y', labelcolor='#ff7f0e')
ax2.set_ylim(0, 1.0)  

# x axis
xticks = np.concatenate([x_std, x_asr])
xticklabels = [f'{p}' for p in params] + [f'{p}' for p in params[1:]]
ax1.set_xticks(xticks)
ax1.set_xticklabels(xticklabels, rotation=45)

# plt.title('Std Group (left) and ASR Group (right)')

# merge legend
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
plt.legend(h1 + h2, l1 + l2, loc='upper right')

plt.tight_layout()
# plt.show()
plt.savefig('denoise.png', dpi=300, bbox_inches='tight')