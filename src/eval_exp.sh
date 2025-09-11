#!/bin/bash

python get_val_feat.py

wait

python main_eval.py -p topk_raw
python main_eval.py -p topk_cluster -nc 15
python main_eval.py -p topk_cluster -nc 20