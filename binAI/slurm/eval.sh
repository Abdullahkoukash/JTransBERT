#!/bin/bash
#SBATCH -J EVAL
#SBATCH -D ./
#SBATCH --partition=All

#SBATCH -o ./%x.%j.%N.out
#SBATCH --get-user-env
#SBATCH --export=ALL


source /home/k/koukash/binary-BERT/binAI/bAI/bin/activate
TOKENIZERS_PARALLELISM=false python run_pipeline.py metrics --model ./MLM_1/bert_model_ep5















