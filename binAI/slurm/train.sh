#!/bin/bash
#SBATCH -J MLM
#SBATCH -D ./
#SBATCH --partition=All

#SBATCH -o ./%x.%j.%N.out
#SBATCH --get-user-env
#SBATCH --export=ALL


source /home/k/koukash/binary-BERT/binAI/bAI/bin/activate
TOKENIZERS_PARALLELISM=false python3 ../run_pipeline.py train
#TOKENIZERS_PARALLELISM=false python3 ../run_pipeline.py train --use_jtrans


