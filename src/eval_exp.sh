#!/bin/bash

#nohup python main_eval.py -p topk_avg -t 0.91 -fcv > avg.log 2>&1 &
#nohup python main_eval.py -p topk_raw -t 0.91 -fcv > raw.log 2>&1 &
#nohup python main_eval.py -p topk_cluster -t 0.91 -nc 15 -fcv > cluster15.log 2>&1 &
#nohup python main_eval.py -p topk_cluster -t 0.91 -nc 5 -fcv > cluster20.log 2>&1 &
#nohup python main_eval.py -p topk_cluster -t 0.91 -nc 20 -fcv > cluster20.log 2>&1 &

nohup python main_eval.py -p topk_avg -t 0.91 -sample -vis > avg.log 2>&1 &
#nohup python main_eval.py -p topk_raw -t 0.91 -vis > raw.log 2>&1 &
#nohup python main_eval.py -p topk_cluster -t 0.91 -nc 5 -vis > cluster5.log 2>&1 &
#nohup python main_eval.py -p topk_cluster -t 0.91 -nc 15 -vis > cluster15.log 2>&1 &
#nohup python main_eval.py -p topk_cluster -t 0.91 -nc 20 -vis > cluster20.log 2>&1 &