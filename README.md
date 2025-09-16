# zero_shot_vlm

## Environment Setting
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

## Pre-processing
From the pre-processing stage to the evaluation stage, the dataset is divided using a 5-fold cross-validation setting based on the given seed.
### Per-Class Embedding Extraction 
```sh
python extracting_embeddings.py

```

### Train Binary Classifier per Class
```sh
# generate dataset
# generate all class
bash run_gen_crop_dataset.sh

# generate specific class
python generate_crop_dataset.py 0 Headstone_without_Mound 42 

# train binary classifier
# train all class
bash run_train_binary_classifier.sh

# train specific class
python train_binary_classifier.py 0 Headstone_without_Mound 42 

```

## Zero-shot Detection Evaluation
```sh
# Run all
bash run_eval_exp.sh

# Run Specific Evaluation
python main_eval.py -p topk_avg -t 0.91 -fcv
```