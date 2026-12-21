"""Downloads the Hugging Face datasets used in the paper into $HF_HOME (run on a login node: compute nodes have no
internet). fedai's data module (flwr_datasets) then reads them from that cache.

    HF_HOME=<root>/datasets/hf python prefetch_datasets.py
"""
from datasets import load_dataset

for name in ['ylecun/mnist', 'zalando-datasets/fashion_mnist', 'uoft-cs/cifar10', 'flwrlabs/cinic10']:
    ds = load_dataset(name)
    print(name, {split: len(d) for split, d in ds.items()}, flush=True)
