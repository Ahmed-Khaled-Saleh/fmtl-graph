"""Head-swap pilot: do shared feature anchors make classification heads interchangeable across clients, and does
the benefit of another client's head depend on how related the two clients are?

Trains SFMTL-Graph with one community for everyone (so the anchors are one shared set per class, aggregated over the
clients that have the class) and no head regularization (lambda_ = 0), so that the only coupling between clients is
the anchor loss. Run it twice, with the anchor loss (lambda_anchor = 0.1) and without it (lambda_anchor = 0, which
is local training). Then, for every pair of clients (k, l), it applies client l's head to client k's features of
k's own local test split:

    swap[k][l] = accuracy of head_l(backbone_k(x)) on client k's test split      (swap[k][k] = own head)

and also a convex mix of all heads per client (weights fitted on k's training split, a conservative stand-in for a
validation split, since k's own head was trained on it), to preview direction 3.

H1 (anchors make heads transferable): off-diagonal swap accuracy is much higher with the anchor loss than without.
H2 (benefit depends on the relation): with label skew, swap accuracy is high for clients with the same classes, lower
with one shared class, and low with none; on Rotated & Masked MNIST (all classes everywhere) it is high everywhere.

Writes <out>/results.json (matrices, label sets and histograms, summaries, test accuracy per round) and
<out>/heads_features.pt (heads, test features and labels, for further analysis).

    python mains/head_swap_pilot.py --data cifar10 --partitioner pathological --anchor 1 --out <dir>
"""
import argparse, json, os, random, sys, time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)                     # cifar10 | mnist_rotated_batched | cinic10 | fashionmnist
p.add_argument('--partitioner', required=True)              # pathological | dirichlet | rotated
p.add_argument('--anchor', type=int, required=True)         # 1: anchor loss on (lambda_anchor = 0.1); 0: off
p.add_argument('--alpha_dir', type=float, default=0.3)      # Dirichlet concentration
p.add_argument('--num_clients', type=int, default=20)
p.add_argument('--rounds', type=int, default=30)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--server', default='roihu')                 # fedai server config: roihu | lumi
p.add_argument('--out', required=True)
p.add_argument('overrides', nargs='*', help='extra Hydra overrides')
args = p.parse_args()

import fedai
FEDAI_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(fedai.__file__)))
sys.path.insert(0, FEDAI_ROOT)
import main as fedai_main                                   # registers fedai's configs in Hydra's ConfigStore  # noqa: E402
from hydra import initialize, compose                       # noqa: E402
from hydra.core.global_hydra import GlobalHydra             # noqa: E402
from omegaconf import OmegaConf                             # noqa: E402
from fedai.data import init_data, prepare_dl                # noqa: E402
from fedai.client_selector import BaseClientSelector        # noqa: E402
from fedai.utils import init_server, get_criterion          # noqa: E402
from fedai.models import create_model                       # noqa: E402

image = {'mnist_rotated_batched': ('[1,28,28]', 'lenet_fedavg'), 'fashionmnist': ('[1,28,28]', 'lenet_fedavg'),
         'cifar10': ('[3,32,32]', 'lenet_cifar10'), 'cinic10': ('[3,32,32]', 'lenet_cifar10')}[args.data]
os.makedirs(args.out, exist_ok=True)
overrides = [
    'algorithm=sfmtl', f'data={args.data}', f'partitioner={args.partitioner}', 'model=lenet',
    f'model.name={image[1]}', f'model.img_size={image[0]}', 'optimizer=sgd', f'server={args.server}',
    f'num_clients={args.num_clients}', 'm=1.0', f'random_seed={args.seed}', f'n_rounds={args.rounds}',
    'project_name=pilot-head-swap',
    'algorithm.community_method=single',                    # one community: one shared anchor set per class
    'algorithm.lambda_=0',                                  # no head regularization: anchors are the only coupling
    f'algorithm.lambda_anchor={0.1 if args.anchor else 0.0}',
    f'server.save_dir={args.out}/save', f'server.checkpoint_dir={args.out}/checkpoints',
    f'server.logs_dir={args.out}/logs', f'server.res_dir={args.out}/res',
] + ([f'partitioner.alpha={args.alpha_dir}'] if args.partitioner == 'dirichlet' else []) + list(args.overrides)

GlobalHydra.instance().clear()
initialize(version_base=None, config_path=None)
cfg = compose('base_config', overrides=overrides)
cfg.now = time.strftime('%Y-%m-%d_%H-%M-%S')
cfg.partitioner.num_partitions = cfg.num_clients
random.seed(cfg.random_seed); np.random.seed(cfg.random_seed); torch.manual_seed(cfg.random_seed)


class CurveWriter:
    "Stands in for WandbWriter: keeps the mean test accuracy of every round."
    def __init__(self): self.curve = []
    def write(self, lst_active_ids, train_res, test_res, t):
        self.curve.append(float(np.mean([r['metrics']['accuracy_score'] for r in test_res])))
        print(f'round {t}: mean test accuracy {self.curve[-1]:.4f}', flush=True)
        return None, None
    def save(self, res): pass
    def finish(self): pass


fds = init_data(cfg)
writer = CurveWriter()
server = init_server(algo_name=cfg.algorithm.name, config=cfg, selector=BaseClientSelector(cfg),
                     criterion=get_criterion(None), fds=fds, writer=writer)
t0 = time.time()
server.train()
train_time = time.time() - t0

# ---- heads, test features and labels of every client, from its final state ----
device = server.device
K, C = cfg.num_clients, cfg.data.num_classes
heads, feats, labels, train_feats, train_labels, label_sets, hists = [], [], [], [], [], [], []


@torch.no_grad()
def features(model, loader):
    zs, ys = [], []
    for b in loader:
        zs.append(model.backbone(b['image'].to(device)).cpu()); ys.append(b['label'].long())
    return torch.cat(zs), torch.cat(ys)


for k in range(K):
    model = create_model(cfg)
    model.load_state_dict(server.state_mgr.get_state(k)['model'])
    model.to(device).eval()
    z, y = features(model, prepare_dl(cfg, k, fds, train=False))
    zt, yt = features(model, prepare_dl(cfg, k, fds, train=True))
    heads.append(model.head.cpu())
    feats.append(z); labels.append(y); train_feats.append(zt); train_labels.append(yt)
    label_sets.append(sorted(set(yt.tolist())))
    hists.append(np.bincount(yt.numpy(), minlength=C) / len(yt))


@torch.no_grad()
def acc(head, z, y): return float((head(z).argmax(1) == y).float().mean())


swap = np.array([[acc(heads[l], feats[k], labels[k]) for l in range(K)] for k in range(K)])
own = np.diag(swap).copy()


def mix_head(k, steps=300):
    "Convex mix of all heads, weights (softmax of free parameters) fitted on client k's training-split features."
    W = torch.stack([h.weight for h in heads]).detach(); B = torch.stack([h.bias for h in heads]).detach()
    logit_w = torch.zeros(K); logit_w[k] = 3.0              # start close to the client's own head
    logit_w.requires_grad_(True)
    opt = torch.optim.Adam([logit_w], lr=0.05)
    z, y = train_feats[k], train_labels[k]
    for _ in range(steps):
        w = logit_w.softmax(0)
        loss = F.cross_entropy(z @ torch.einsum('l,lcd->cd', w, W).T + torch.einsum('l,lc->c', w, B), y)
        opt.zero_grad(); loss.backward(); opt.step()
    w = logit_w.softmax(0).detach()
    Wm, Bm = torch.einsum('l,lcd->cd', w, W), torch.einsum('l,lc->c', w, B)
    with torch.no_grad():
        a = float(((feats[k] @ Wm.T + Bm).argmax(1) == labels[k]).float().mean())
    return a, w.numpy()


mix = [mix_head(k) for k in range(K)]
mix_acc = np.array([m[0] for m in mix]); mix_w = np.stack([m[1] for m in mix])

# ---- summaries: swap accuracy relative to the own head, by how related the two clients are ----
by_rel = defaultdict(list)
for k in range(K):
    for l in range(K):
        if k == l:
            continue
        shared = len(set(label_sets[k]) & set(label_sets[l]))
        rel = ('same classes' if set(label_sets[k]) == set(label_sets[l]) else
               f'{shared} shared' if shared < len(label_sets[k]) else 'superset')
        by_rel[rel].append((swap[k][l], swap[k][l] / max(own[k], 1e-8)))
hist_sim = np.array([[float(np.dot(hists[k], hists[l]) / (np.linalg.norm(hists[k]) * np.linalg.norm(hists[l]) + 1e-12))
                      for l in range(K)] for k in range(K)])
off = ~np.eye(K, dtype=bool)
summary = {
    'own_head_acc_mean': float(own.mean()),
    'swap_acc_offdiag_mean': float(swap[off].mean()),
    'swap_over_own_offdiag_mean': float((swap / own[:, None])[off].mean()),
    'by_relation': {r: {'pairs': len(v), 'swap_acc': float(np.mean([a for a, _ in v])),
                        'swap_over_own': float(np.mean([b for _, b in v]))} for r, v in sorted(by_rel.items())},
    'corr_swap_vs_label_hist_cosine': float(np.corrcoef(swap[off], hist_sim[off])[0, 1]) if K > 2 else None,
    'mix_acc_mean': float(mix_acc.mean()),
    'mix_minus_own_mean': float((mix_acc - own).mean()),
    'clients_mix_better_than_own': int((mix_acc > own + 1e-9).sum()),
    'clients_mix_worse_than_own': int((mix_acc < own - 1e-9).sum()),
}
res = {'args': vars(args), 'cfg': OmegaConf.to_container(cfg, resolve=True), 'train_seconds': train_time,
       'test_acc_per_round': writer.curve, 'label_sets': label_sets, 'label_hists': [h.tolist() for h in hists],
       'swap': swap.tolist(), 'own': own.tolist(), 'mix_acc': mix_acc.tolist(), 'mix_weights': mix_w.tolist(),
       'label_hist_cosine': hist_sim.tolist(), 'summary': summary}
json.dump(res, open(os.path.join(args.out, 'results.json'), 'w'), indent=1)
torch.save({'heads': [h.state_dict() for h in heads], 'feats': feats, 'labels': labels, 'label_sets': label_sets},
           os.path.join(args.out, 'heads_features.pt'))
print(json.dumps(summary, indent=1), flush=True)
