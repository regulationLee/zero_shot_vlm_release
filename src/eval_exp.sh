#!/bin/bash

python get_val_feat.py -did 0

wait

python main_eval.py -p topk_raw
python main_eval.py -p topk_cluster -nc 15
python main_eval.py -p topk_cluster -nc 20