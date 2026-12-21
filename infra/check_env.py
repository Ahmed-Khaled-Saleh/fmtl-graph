"""Run by check.sh on a GPU node, with the venv's python: does torch see the GPU, does fedai import with its
dependencies, are the datasets in the Hugging Face cache, does wandb work? Prints ok / FAIL per check; exits 1 if
anything failed."""
import os, sys, traceback

# As the experiment jobs: datasets from the cache only, so they must already be in $HF_DATASETS_CACHE (prefetch_datasets.py)
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')

failed = []


def check(name, fn):
    try:
        out = fn()
        print(f'  ok    {name}' + (f': {out}' if out else ''), flush=True)
    except BaseException as e:
        failed.append(name)
        print(f'  FAIL  {name}: {type(e).__name__}: {e}', flush=True)
        if os.environ.get('VERBOSE'):
            traceback.print_exc()


def gpu():
    import torch
    assert torch.cuda.is_available(), 'no GPU visible (a GPU node?)'
    x = torch.randn(8, 3, 32, 32, device='cuda')
    y = torch.nn.Conv2d(3, 16, 5).cuda()(x).relu().mean()
    torch.cuda.synchronize()
    return f'{torch.__version__}, {torch.cuda.get_device_name(0)}, conv {y.item():.3f}'


def imports():
    import fedai, community, networkx, flwr_datasets, hydra, omegaconf, wandb, dotenv
    from fedai.servers.sfmtl import SFMTLServer
    from fedai.clients.sfmtl import SFMTLClient
    return fedai.__file__


def datasets():
    from datasets import load_dataset
    sizes = {}
    for name in ['ylecun/mnist', 'zalando-datasets/fashion_mnist', 'uoft-cs/cifar10', 'flwrlabs/cinic10']:
        sizes[name.split('/')[1]] = len(load_dataset(name, split='train'))
    return str(sizes)


def wandb_offline():
    import wandb
    run = wandb.init(mode='offline', dir=f'/tmp/{os.getpid()}', project='check')
    run.log({'x': 1}); run.finish()
    return wandb.__version__


check('torch on the GPU', gpu)
check('fedai and its dependencies', imports)
check(f'datasets in the cache ({os.environ.get("HF_DATASETS_CACHE")})', datasets)
check('wandb (offline)', wandb_offline)
print()
if failed:
    print(f'{len(failed)} FAILED: ' + ', '.join(failed))
    sys.exit(1)
print('all ok')
