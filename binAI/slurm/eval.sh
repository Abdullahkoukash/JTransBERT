#!/bin/bash
#SBATCH -J EVAL
#SBATCH -D ./
#SBATCH --partition=NvidiaAll

#SBATCH -o ./%x.%j.%N.out
#SBATCH --get-user-env
#SBATCH --export=ALL


source /home/k/koukash/binary-BERT/binAI/bAI/bin/activate

python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python3 -c "import torch; print(f'CUDA name: {torch.cuda.get_device_name(0)}')"

TOKENIZERS_PARALLELISM=false python run_pipeline.py metrics --model ./MLM_1/bert_model_ep5















