# zero_shot_vlm

### Environment Setting
```sh
cd fl_platform

pyenv install 3.10
pyenv local 3.10

python -m venv venv
source venv/bin/activate

pip install --upgrade pip
# if cuda version 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### Pre-processing
From the pre-processing stage to the evaluation stage, the process is carried out using a 5-fold cross-validation data setup with a fixed seed.

#### Per-Class Embedding Extraction 
```sh
python extracting_embeddings.py
```

#### Train Binary Classifier per Class
```sh
bash run_gen_crop_dataset.sh
bash run_train_binary_classifier.sh
```

### Zero-shot Detection Evaluation
#### Run all
```sh
bash run_eval_exp.sh
```

#### Run Specific Evaluation
```sh
python main_eval.py -p topk_avg -t 0.91 -fcv
```