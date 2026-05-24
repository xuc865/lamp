#   LAMP: Long-tailed Multimodal Prompt Learning for Vision-Language Models  

This is the source code for the paper: LAMP: Long-tailed Multimodal Prompt Learning.
 
## What's New:
2025.9 We release the code !

## Install

One-click setup (conda + PyTorch + [Dassl.pytorch](https://github.com/KaiyangZhou/Dassl.pytorch) + dependencies):

```bash
bash install_env.sh
conda activate lamp
source env.sh
```

Options: `bash install_env.sh --cpu` (no GPU), `ENV_NAME=myenv bash install_env.sh`, `USE_CONDA=0 bash install_env.sh` (use `.venv` instead).

This code is built on [CoOp](https://github.com/KaiyangZhou/CoOp) / [Candle](https://github.com/shijxcs/Candle/). Prepare datasets separately and set `DATA` in `scripts/promptlt/*.sh`.

## Run
Please refer to the running scripts under `scripts/promptlt` for different experimental settings.  

Make sure to change the path of `DATA` in corresponding scripts and run the commands under the main directory.  

In `run_example.sh`, I provide some examples on how to run the model.
