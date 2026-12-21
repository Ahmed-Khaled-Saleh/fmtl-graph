"""Downloads the Hugging Face datasets used in the paper into $HF_DATASETS_CACHE. Run once, on a login node; the jobs
then read them from that cache in offline mode (fedai's data module, through flwr_datasets).

    HF_DATASETS_CACHE=<root>/datasets/hf python prefetch_datasets.py
"""
from datasets import load_dataset

for name in ['ylecun/mnist', 'zalando-datasets/fashion_mnist', 'uoft-cs/cifar10', 'flwrlabs/cinic10']:
    ds = load_dataset(name)
    print(name, {split: len(d) for split, d in ds.items()}, flush=True)
