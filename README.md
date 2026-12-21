# fmtl-graph

Code for the paper :

Distributed Multi-Task learning over graph: A game-theoritic approach.

You can run the code and the baselines using the slurm job files in the `jobs` directory. Every method has a sepearate config file, yaml file, the specifies the hyperparmeters, the model, and the datasets. We use the `fedai` library to implement all methods. see [here](https://github.com/Ahmed-Khaled-Saleh/fedai).

## Environment (`infra/`)

The experiments run fedai, so the environment is fedai and its dependencies (read from fedai's `pyproject.toml`).
fedai is cloned next to this repo and installed in editable mode: a `git pull` in fedai needs no reinstall.
The four datasets (MNIST, Fashion-MNIST, CIFAR-10, CINIC-10, from the Hugging Face Hub) are downloaded once into
`<root>/datasets/hf` (`HF_DATASETS_CACHE`; your own `HF_HOME` is left as it is). Compute nodes have no internet.

| | Roihu (`project_2009050`) | Lumi (`project_462001387`) |
|---|---|---|
| code | `/projappl/project_2009050/{fmtl-graph,fedai}` | `/projappl/project_462001387/{fmtl-graph,fedai}` |
| env | venv on `python-pytorch/2.10`: `/scratch/project_2009050/$USER/venvs/fmtl-graph` | container `/scratch/project_462001387/$USER/containers/fmtl-graph-latest.sif` + thin venv `/scratch/project_462001387/$USER/venvs/fmtl-graph` |
| datasets | `/scratch/project_2009050/datasets/hf` | `/scratch/project_462001387/datasets/hf` |

Roihu (once, and after a change to fedai's dependencies):

```bash
unset CODE
cd /projappl/project_2009050 && git clone https://github.com/Ahmed-Khaled-Saleh/fmtl-graph.git   # or git pull
cd fmtl-graph
bash infra/roihu/setup_venv.sh        # login node: clones fedai, venv, datasets
sbatch infra/roihu/check.sh           # GPU node: GPU, imports, datasets, wandb -> check.o<job id>
```

Lumi (`build.sh` only when fedai's dependencies change; then `setup_dev.sh`):

```bash
unset CODE
cd /projappl/project_462001387 && git clone https://github.com/Ahmed-Khaled-Saleh/fmtl-graph.git   # or git pull
git clone https://github.com/Ahmed-Khaled-Saleh/fedai.git                                          # or git pull
cd fmtl-graph
sbatch infra/lumi/build.sh            # builds the container (~1 h), links fmtl-graph-latest.sif
bash infra/lumi/setup_dev.sh          # login node, after the build: venv over the container, datasets
sbatch infra/lumi/check.sh
```

`WANDB_API_KEY` must be in the environment or in a `.env` file in the folder the run starts from.
The 2026 reruns use fedai's own `main.py` and `jobs/roihu/` (this repo's `main.py` uses the pre-2026 fedai API).
To run them with this venv: `VENV=/scratch/project_2009050/$USER/venvs/fmtl-graph sbatch ...`.
