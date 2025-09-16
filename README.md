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

### Preprocessing
#### Per-Class Embedding Extraction 
```sh
python extracting_embeddings.py
```

#### Train Binary Classifier per Class
```sh
bash run_gen_crop_dataset.sh
bash run_train_binary_classifier.sh
```