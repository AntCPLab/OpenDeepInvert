import os

os.environ["OPENBLAS_NUM_THREADS"] = "64"
os.environ["OMP_NUM_THREADS"] = "64"
os.environ["MKL_NUM_THREADS"] = "64"

from sklearn.cluster import KMeans
import torch

c = KMeans(n_clusters=100, random_state=0)
a = torch.arange(43300*768).view(43300, 768)
c.fit(a)