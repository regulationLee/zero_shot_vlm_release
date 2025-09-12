#!/bin/bash

###### visualization
#nohup python main_eval.py -p topk_avg -t 0.91 -vis > avg.log 2>&1 &
#nohup python main_eval.py -p topk_raw -t 0.91 -vis > raw.log 2>&1 &
#nohup python main_eval.py -p topk_cluster -t 0.91 -nc 5 -vis > cluster5.log 2>&1 &
#nohup python main_eval.py -p topk_cluster -t 0.91 -nc 15 -vis > cluster15.log 2>&1 &

tau_list=(0.91 0.93 0.95 0.97 0.99)

for TAU in "${tau_list[@]}"
do
  nohup python main_eval.py -p topk_avg -t ${TAU} -fcv > avg.log 2>&1 &
  nohup python main_eval.py -p topk_raw -t ${TAU} -fcv > raw.log 2>&1 &
  nohup python main_eval.py -p topk_cluster -t ${TAU} -nc 5 -fcv > cluster5.log 2>&1 &
  nohup python main_eval.py -p topk_cluster -t ${TAU} -nc 15 -fcv > cluster15.log 2>&1 &
  nohup python main_eval.py -p topk_cluster -t ${TAU} -nc 30 -fcv > cluster15.log 2>&1 &
done

