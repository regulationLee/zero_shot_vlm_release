#!/bin/bash

nohup python main_eval.py -p topk_raw -fcv > raw.log 2>&1 &
nohup python main_eval.py -p topk_cluster -nc 15 -fcv > cluster15.log 2>&1 &
nohup python main_eval.py -p topk_cluster -nc 20 -fcv > cluster20.log 2>&1 &