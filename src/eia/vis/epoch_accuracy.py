import numpy as np

from eia.vis import plot_bars

# acc = np.array([[0.4045, 0.4976, 0.5524, 0.5887, 0.6104],
#                  [0.6443, 0.7262, 0.7678, 0.7929, 0.809],
#                  [0.91, 0.9374, 0.9487, 0.9532, 0.9584]])
acc = np.array([[0.4045, 0.4976, 0.5524, 0.5887,],
                 [0.6443, 0.7262, 0.7678, 0.7929, ],
                 [0.91, 0.9374, 0.9487, 0.9532,]])

dim0_labels = ['Top-1', 'Top-5', 'Top-100']

plot_bars(acc, dim0_labels, x_name='Epoch', y_name='Accuracy', file_name='6-epoch_acc.pdf')


acc = np.array([[0.3062, 0.2815, 0.2707, 0.2659,],
                 [0.5333, 0.4955, 0.4754, 0.472,],
                 [0.8416, 0.7978, 0.7981, 0.7885,]])

dim0_labels = ['Top-1', 'Top-5', 'Top-100']

plot_bars(acc, dim0_labels, x_name='Epoch', y_name='Accuracy', file_name='7-epoch_acc.pdf')