# Per-model environments

Each of the seven TSFMs evaluated in this repository (Chronos, Kairos,
Moirai-1, Moirai-2, TimesFM 2.0, TiRex, VisionTS) ships with its own
upstream installation recipe. The commands below mirror those recipes;
they are *not* author contributions. Run each block in a fresh conda
environment so dependencies do not collide.

Common setup, used by all environments below:

```bash
export DATA_ROOT=/path/to/data
export GIFTEVAL_ROOT=$DATA_ROOT/GIFT-Eval
export GIFTEVAL_PRETRAIN_ROOT=$DATA_ROOT/GIFT-Eval-Pretrain
export GIFT_EVAL=$GIFTEVAL_ROOT
export OUTPUT_DIR=outputs
export CHECKPOINT_ROOT=/path/to/checkpoints
```

The lightweight references (`scratch_cnn`, `scratch_transformer`, `stat`), the
audit and the tests only need `requirements.txt`:

```bash
conda create -n tsfmaudit python=3.10 -y
conda activate tsfmaudit
pip install -r requirements.txt
```

If you want the GIFT-Eval package itself inside an environment, clone it
*outside* the repository and install in editable mode:

```bash
mkdir -p external
git clone --depth 1 https://github.com/SalesforceAIResearch/gift-eval.git external/gift-eval
pip install -e "external/gift-eval[baseline]"
```

## Chronos / Chronos-Bolt

Defaults: `CHRONOS_MODEL=amazon/chronos-bolt-base`, wrapper imports
`from chronos import BaseChronosPipeline`.

```bash
conda create -n tsfm-chronos python=3.10 -y
conda activate tsfm-chronos

pip install -r requirements.txt
pip install chronos-forecasting

export CHRONOS_MODEL=amazon/chronos-bolt-base
python run_probe.py --model chronos
```

## Kairos

Defaults: `KAIROS_MODEL=mldi-lab/Kairos_50m`, optional `KAIROS_REPO`
points at a local Kairos source checkout.

```bash
conda create -n tsfm-kairos python=3.10 -y
conda activate tsfm-kairos

mkdir -p external
git clone --depth 1 https://github.com/foundation-model-research/Kairos.git external/Kairos
pip install -r external/Kairos/requirements.txt

pip install -r requirements.txt
pip install gluonts==0.14.4 python-dotenv datasets==3.5.1

export KAIROS_REPO=$PWD/external/Kairos
export KAIROS_MODEL=mldi-lab/Kairos_50m
python run_probe.py --model kairos
```

## Moirai-1

Defaults: `MOIRAI_MODEL=Salesforce/moirai-1.0-R-small`.

```bash
conda create -n tsfm-moirai1 python=3.10 -y
conda activate tsfm-moirai1

pip install -r requirements.txt
pip install uni2ts
pip install gluonts==0.15.1

export MOIRAI_MODEL=Salesforce/moirai-1.0-R-small
python run_probe.py --model moirai1
```

## Moirai-2

Defaults: `MOIRAI2_MODEL=Salesforce/moirai-2.0-R-small`.

```bash
conda create -n tsfm-moirai2 python=3.10 -y
conda activate tsfm-moirai2

pip install -r requirements.txt
pip install uni2ts
pip install gluonts==0.15.1

export MOIRAI2_MODEL=Salesforce/moirai-2.0-R-small
python run_probe.py --model moirai2
```

## TimesFM 2.0

Defaults: `TIMESFM_MODEL=google/timesfm-2.0-500m-pytorch`, wrapper uses
`timesfm.TimesFm`. This repository targets the PyTorch checkpoint.

```bash
conda create -n tsfm-timesfm python=3.11 -y
conda activate tsfm-timesfm

pip install -r requirements.txt
pip install "timesfm[torch]==1.3.0"   # 2.x dropped the TimesFm/TimesFmHparams API

export TIMESFM_MODEL=google/timesfm-2.0-500m-pytorch
python run_probe.py --model timesfm
```

## TiRex

Defaults: `TIREX_MODEL=NX-AI/TiRex`, optional `TIREX_REPO` for a local
source checkout. TiRex requires an NVIDIA GPU with CUDA compute
capability >= 8.0.

```bash
conda create -c conda-forge \
  python=3.11 pip cuda=12.4 cuda-nvcc=12.4 \
  gxx_linux-64=11.4.0 compilers cmake ninja \
  cuda-toolkit=12.4 cuda-cccl=12.4 \
  --name tsfm-tirex -y
conda activate tsfm-tirex

pip install -r requirements.txt
pip install "tirex-ts[all]==1.2.0"

export TIREX_MODEL=NX-AI/TiRex
python run_probe.py --model tirex
```

If you use a local TiRex checkout instead of the PyPI package, set
`TIREX_REPO=/path/to/external/tirex`.

## VisionTS

Defaults: `VISIONTS_ARCH=mae_base`; `VISIONTS_CKPT_DIR` must contain
`mae_visualize_vit_base.pth`. The upstream recipe pins torch 1.7.1, which this
repository does not support (torch >= 2.1 is needed). The reported traces were
reproduced with Python 3.10 and a recent torch.

```bash
conda create -n tsfm-visionts python=3.10 -y
conda activate tsfm-visionts

pip install -r requirements.txt
pip install visionts

export VISIONTS_ARCH=mae_base
export VISIONTS_CKPT_DIR=$CHECKPOINT_ROOT/visionts
python run_probe.py --model visionts
```

## Versions used for verification

| Model | Python | torch | Package |
|---|---|---|---|
| Chronos | 3.10 | 2.9.1 | chronos-forecasting 2.0.0 |
| Kairos | 3.10 | 2.6.0 | source checkout |
| Moirai-1 / Moirai-2 | 3.10 | 2.9.1 | uni2ts 2.0.0 |
| TimesFM 2.0 | 3.11 | 2.6.0 | timesfm 1.3.0 |
| TiRex | 3.11 | 2.9.1 | tirex-ts 1.2.0 |
| VisionTS | 3.10 | 2.9.1 | visionts 1.0.1 |
| ScratchCNN / ScratchTransformer / Stat | 3.10 | 2.9.1 | statsmodels 0.14.5 |
