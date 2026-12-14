import matplotlib.pyplot as plt
import numpy as np

def plot(y_tbs, y_deml, y_invbert, y_deepinvert, y_acc, acc_legend, file_name):
    n = len(y_acc)
    x = np.arange(1, n+1)

    fig, ax1 = plt.subplots(figsize=(5, 4))

    left_color = 'red'
    right_color = 'dodgerblue'
    # left y axis
    line1, = ax1.plot(x, y_tbs, color=left_color, alpha=0.6, linestyle='--', marker='o',
                    label='TBS')
    line2, = ax1.plot(x, y_deml, color=left_color, alpha=0.6, linestyle='--', marker='s',
                    label='DEML')
    line3, = ax1.plot(x, y_invbert, color=left_color, alpha=0.6, linestyle='--', marker='x',
                    label='InvBert')
    line4, = ax1.plot(x, y_deepinvert, color=left_color, alpha=0.6, linestyle='--', marker='*',
                    label='DeepInvert')
    

    ax1.set_xticks(x)
    ax1.set_xticklabels([1, 3, 5, 10, 15], fontsize=13)
    ax1.set_xlabel(r'$\epsilon$', fontsize=15)
    ax1.set_ylabel('Top-1 ASR', color=left_color, fontsize=15)
    ax1.tick_params(axis='y', labelcolor=left_color, labelsize=13)

    # Right y axis
    ax2 = ax1.twinx()
    line5, = ax2.plot(x, y_acc, color=right_color, alpha=0.6, linestyle='-.', marker='^',
                    label=acc_legend)

    ax2.set_ylabel('Task Accuracy', color=right_color, fontsize=15)
    ax2.tick_params(axis='y', labelcolor=right_color, labelsize=13)

    # Merge legend
    lines = [line1, line2, line3, line4, line5]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='best', fontsize=13)

    plt.tight_layout()
    # plt.show()
    plt.savefig(file_name, dpi=300, bbox_inches='tight')

### SST2
textobfus_acc = np.array([0.9, 0.907, 0.923, 0.937, 0.936])
textobfus_tbs = np.array([0.0, 0.008, 0.447, 0.878, 0.972])
textobfus_deml = np.array([0.0, 0.005, 0.405, 0.585, 0.604])
textobfus_invbert = np.array([0.074, 0.793, 0.999, 1, 1])
textobfus_deepinvert = np.array([0.163, 0.916, 1, 1, 1])
plot(textobfus_tbs, textobfus_deml, textobfus_invbert, textobfus_deepinvert, textobfus_acc, 'Accuracy', '8-dp-textobfus-sst2.pdf')

dpnr_acc = np.array([0.865, 0.866, 0.862, 0.872, 0.883])
dpnr_tbs = np.array([0.0, 0.0, 0.002, 0.042, 0.312])
dpnr_deml = np.array([0.0, 0.0, 0.002, 0.02, 0.257])
dpnr_invbert = np.array([0.044, 0.1, 0.228, 0.635, 0.773])
dpnr_deepinvert = np.array([0.128, 0.199, 0.319, 0.773, 0.861])
plot(dpnr_tbs, dpnr_deml, dpnr_invbert, dpnr_deepinvert, dpnr_acc, 'Accuracy', '8-dp-dpnr-sst2.pdf')

cape_acc = np.array([0.768, 0.866, 0.878, 0.882, 0.891])
cape_tbs = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
cape_deml = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
cape_invbert = np.array([0.042, 0.092, 0.12, 0.128, 0.127])
cape_deepinvert = np.array([0.126, 0.126, 0.127, 0.127, 0.127])
plot(cape_tbs, cape_deml, cape_invbert, cape_deepinvert, cape_acc, 'Accuracy', '8-dp-cape-sst2.pdf')

dpforward_acc = np.array([0.856, 0.857, 0.857, 0.883, 0.881])
dpforward_tbs = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
dpforward_deml = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
dpforward_invbert = np.array([0.091, 0.1, 0.111, 0.115, 0.118])
dpforward_deepinvert = np.array([0.127, 0.127, 0.126, 0.127, 0.126])
plot(dpforward_tbs, dpforward_deml, dpforward_invbert, dpforward_deepinvert, dpforward_acc, 'Accuracy', '8-dp-dpfoward-sst2.pdf')


### CoNLL 2003
textobfus_acc = np.array([0.664, 0.931, 0.943, 0.95, 0.952])
textobfus_tbs = np.array([0.001, 0.128, 0.387, 0.868, 0.968])
textobfus_deml = np.array([0.002, 0.133, 0.356, 0.612, 0.631])
textobfus_invbert = np.array([0.188, 0.932, 0.994, 0.998, 1])
textobfus_deepinvert = np.array([0.415, 0.957, 0.994, 0.999, 1])
plot(textobfus_tbs, textobfus_deml, textobfus_invbert, textobfus_deepinvert, textobfus_acc, 'F1', '8-dp-textobfus-conll.pdf')

dpnr_acc = np.array([0, 0.344, 0.43, 0.43, 0.462])
dpnr_tbs = np.array([0.001, 0.001, 0.002, 0.02, 0.021])
dpnr_deml = np.array([0.001, 0.002, 0.002, 0.007, 0.014])
dpnr_invbert = np.array([0.038, 0.075, 0.117, 0.306, 0.477])
dpnr_deepinvert = np.array([0.042, 0.108, 0.162, 0.383, 0.603])
plot(dpnr_tbs, dpnr_deml, dpnr_invbert, dpnr_deepinvert, dpnr_acc, 'F1', '8-dp-dpnr-conll.pdf')

cape_acc = np.array([0, 0, 0, 0, 0])
cape_tbs = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
cape_deml = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
cape_invbert = np.array([0.037, 0.046, 0.073, 0.096, 0.099])
cape_deepinvert = np.array([0.045, 0.061, 0.063, 0.09, 0.094])
plot(cape_tbs, cape_deml, cape_invbert, cape_deepinvert, cape_acc, 'F1', '8-dp-cape-conll.pdf')

dpforward_acc = np.array([0, 0, 0, 0, 0])
dpforward_tbs = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
dpforward_deml = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
dpforward_invbert = np.array([0.04, 0.047, 0.06, 0.068, 0.073])
dpforward_deepinvert = np.array([0.056, 0.06, 0.064, 0.064, 0.067])
plot(dpforward_tbs, dpforward_deml, dpforward_invbert, dpforward_deepinvert, dpforward_acc, 'F1', '8-dp-dpfoward-conll.pdf')

