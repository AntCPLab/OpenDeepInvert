
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def project(*vecs):
    vecs = np.concatenate(vecs, axis=0)
    tsne = TSNE(n_components=2, perplexity=20, random_state=42)
    proj = tsne.fit_transform(vecs)
    return proj

color_groups = [['red', 'green', 'yellow', 'cyan'], []]
sel_colors = ['orange', 'purple', 'gray', 'cyan',  'magenta', 'red', 'green', 'yellow',  'blue']
sel_markers = ['^', '*', '.', 'o', 'x']

def plot_contrastive_point_groups(*groups, title="", file_name=None):
    vecs = [vec for group in groups for vec in group]
    proj = project(*vecs)
    # colors = (['red'] * len(sentences1) + ['green'] * len(sentences1) # + ['yellow'] * len(sentences1) 
    #         + ['blue'] * len(sentences2) + ['purple'] * len(sentences2) #+ ['gray'] * len(sentences2)
    #         )
    colors = [color_groups[i][j] for i in range(len(groups)) for j in range(len(groups[i])) for _ in range(len(groups[i][j]))]

    plt.figure(figsize=(10, 8))
    plt.scatter(proj[:,0], proj[:,1], c=colors, alpha=0.8)

    for (x,y), c in zip(proj, colors):
        plt.text(x, y, "", fontsize=9, color=c)

    plt.title(f'{title}')
    plt.axis('off')
    plt.tight_layout()
    # plt.show()
    plt.savefig(file_name, dpi=300, bbox_inches='tight')


# def plot_point_groups(*groups, group_marker_indices=None, group_color_indices=None, title="", file_name=None):
#     proj = project(*groups)

#     if group_marker_indices is None:
#         group_marker_indices = range(len(groups))
#     if group_color_indices is None:
#         group_color_indices = [[i for _ in range(len(groups[i]))] for i in range(len(groups))]

#     plt.figure(figsize=(10, 8))
#     group_start = 0
#     for i in range(len(groups)):
#         m_colors = [sel_colors[j] for j in group_color_indices[i]]
#         group_end = group_start + len(groups[i])
#         plt.scatter(proj[group_start:group_end,0], proj[group_start:group_end,1], marker=sel_markers[group_marker_indices[i]], c=m_colors, alpha=0.8)
#         group_start = group_end

#     # for (x,y), c in zip(proj, colors):
#     #     plt.text(x, y, "", fontsize=9, color=c)

#     plt.title(f'{title}')
#     plt.axis('off')
#     plt.tight_layout()
#     # plt.show()
#     plt.savefig(file_name, dpi=300, bbox_inches='tight')

def plot_point_groups(*groups,
                      group_marker_indices=None, 
                      point_color_indices=None, 
                      marker_legends=None, 
                      color_legends=None, 
                      title="", 
                      file_name=None,
                      swap_xy=False,
                      point_text=None,
                      point_text_fontsize=9,
                      legend_pos=None,
                      legend_fontsize=18,
                      figsize=(10, 6)):
    proj = project(*groups)
    # This is just for better visual alignment between different projections in some cases.
    if swap_xy:
        proj = proj[:, [1, 0]]

    if group_marker_indices is None:
        group_marker_indices = range(len(groups))
    if point_color_indices is None:
        point_color_indices = [[i for _ in range(len(groups[i]))] for i in range(len(groups))]
    if legend_pos is None:
        legend_pos = 'best'

    plt.figure(figsize=figsize)
    group_start = 0
    for i in range(len(groups)):
        m_colors = [sel_colors[j] for j in point_color_indices[i]]
        group_end = group_start + len(groups[i])
        plt.scatter(proj[group_start:group_end,0], proj[group_start:group_end,1], marker=sel_markers[group_marker_indices[i]], c=m_colors, alpha=0.8, s=120)
        group_start = group_end

    if point_text is not None:
        for txt, (x,y) in zip(point_text, proj):
            plt.annotate(text=txt, xy=(x, y), xytext=(0,-10), fontsize=point_text_fontsize, textcoords='offset points', ha='center', va='top')

    if color_legends is None:
        shape_handles = [Line2D([0], [0], marker=sel_markers[group_marker_indices[i]], markerfacecolor='none', markeredgecolor='black', linestyle='None', markersize=12, label=marker_legends[i]) for i in range(len(groups))]
        plt.legend(handles = shape_handles, fontsize=legend_fontsize, loc=legend_pos)
    elif color_legends == 'inshape':
        shape_handles = [Line2D([0], [0], marker=sel_markers[group_marker_indices[i]], color=sel_colors[i], linestyle='None', markersize=12, label=marker_legends[i]) for i in range(len(groups))]
        plt.legend(handles = shape_handles, fontsize=legend_fontsize, loc=legend_pos)
    else:
        shape_handles = [Line2D([0], [0], marker=sel_markers[group_marker_indices[i]], markerfacecolor='none', markeredgecolor='black', linestyle='None', markersize=12, label=marker_legends[i]) for i in range(len(groups))]
        color_handles = [Patch(facecolor=sel_colors[i], label=color_legends[i]) for i in range(len(color_legends))]
        plt.legend(handles = shape_handles + color_handles, fontsize=legend_fontsize, loc=legend_pos)

    plt.title(f'{title}')
    plt.axis('off')
    plt.tight_layout()
    # plt.show()
    plt.savefig(file_name, dpi=300, bbox_inches='tight')




def plot_bars(data, dim0_labels, dim1_labels=None, x_name=None, y_name=None, file_name=None):

    labels = [f'Model {i+1}' for i in range(5)]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    x = np.arange(len(data[0]))
    prev = np.zeros(len(data[0]))
    for i in range(len(data)):
        bar = ax.bar(
            x,
            data[i] - prev,
            bottom = prev,
            color=sel_colors[i],
            # edgecolor='black',
            label=dim0_labels[i]
        )
        prev = data[i]

    ax.tick_params(axis='both', which='major', labelsize=16) 

    ax.set_xticks(x)
    if dim1_labels is not None:
        ax.set_xticklabels(dim1_labels)

    if x_name is not None:
        ax.set_xlabel(x_name, fontsize=20)
    if y_name is not None:
        ax.set_ylabel(y_name, fontsize=20)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
        spine.set_color('black')

    ax.legend(
        loc='lower center',
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=True,
        framealpha=1.0,
        edgecolor='black',
        fontsize=17
    )

    plt.tight_layout()
    # plt.show()
    plt.savefig(file_name, dpi=300, bbox_inches='tight')