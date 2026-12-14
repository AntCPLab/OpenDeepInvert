from datasets import Dataset

def samples(dataset: Dataset, start = 0, batch = 16, seed = None):
    if seed is not None:
        dataset = dataset.shuffle(seed=seed)
    indices = [start+i for i in range(batch)]
    return dataset.select(indices)
