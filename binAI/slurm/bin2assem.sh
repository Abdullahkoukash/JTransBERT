#!/bin/bash
#SBATCH -J TR-X64
#SBATCH -D ./
#SBATCH --partition=All

#SBATCH -o ./%x.%j.%N.out
#SBATCH --get-user-env
#SBATCH --export=ALL


source /home/k/koukash/binary-BERT/binAI/bAI/bin/activate
python3 ../src/new_dis.py
