#!/bin/bash

python main_eval.py -p topk_raw -fcv
python main_eval.py -p topk_cluster -nc 15 -fcv
python main_eval.py -p topk_cluster -nc 20 -fcv