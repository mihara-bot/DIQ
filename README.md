# DIQ
Official repo for paper: Towards Efficient Medical Reasoning with Minimal Fine-Tuning Data

## Prerequisites

You only need to install basic packages like Transformers and Pytorch.



## Run

Check different settings in scripts/select_data.sh

## Example: Difficulty Classifier

Before running the scripts, please set the following basic configurations at the top of your script:

```bash
# Basic configs
NUM_GPUS=8
DEFAULT_BATCH_SIZE=256
DEFAULT_MAX_LENGTH=512  
DATASET=ultramedical
```

  - **`NUM_GPUS`**: The number of GPUs to use for training and inference.
  - **`DEFAULT_BATCH_SIZE`**: The default batch size for inference.
  - **`DEFAULT_MAX_LENGTH`**: The default maximum length for input text.
  - **`DATASET`**: The name of the dataset (optional, used for identification).

-----

### 🚀 1. Model Training

Use the following command to train a text classification model.

#### Usage

```bash
torchrun --nproc_per_node=$NUM_GPUS train_singletask.py \
    --pretrained_model_name_or_path biomedbert_path \
    --data_folder data_folder \
    --input_key question \
    --label_key overall_difficulty \
    --num_labels 5 \
    --output_dir output_classifier_path \
    --seed 42 \
    --max_length 512 \
    --batch_size 64 \
    --learning_rate 3e-5 \
    --num_train_epochs 10 \
    --num_workers 16
```

#### Argument Descriptions

  - `--pretrained_model_name_or_path`: Path to a pretrained model (e.g., a local folder containing a `BioMedBERT` model).
  - `--data_folder`: Path to the folder containing your training and validation data (e.g., `train.jsonl`, `val.jsonl`).
  - `--input_key`: The column name for the input text in your data files (e.g., `question`).
  - `--label_key`: The column name for the label in your data files (e.g., `overall_difficulty`).
  - `--num_labels`: The number of classes for classification.
  - `--output_dir`: The directory where model checkpoints and results will be saved.
  - `--seed`: The random seed for reproducibility.
  - `--max_length`: The maximum sequence length for the input text.
  - `--batch_size`: The training batch size per GPU.
  - `--learning_rate`: The learning rate for the optimizer.
  - `--num_train_epochs`: The total number of training epochs to perform.
  - `--num_workers`: The number of worker threads for the data loader.

-----

### 💡 2. Inference

Perform inference on new data using a trained model.

#### Usage

```bash
torchrun --nproc_per_node=$NUM_GPUS infer_scale.py \
    --batch_size $DEFAULT_BATCH_SIZE \
    --max_length $DEFAULT_MAX_LENGTH \
    --model_path output_classifier_path \
    --data_path data_path_to_infer \
    --input_key question \
    --output_path save_path \
    --label_names 1 2 3 4 5
```

#### Argument Descriptions

  - `--model_path`: Path to the trained classification model (i.e., the `output_classifier_path` from the training step).
  - `--data_path`: Path to the data file you want to perform inference on (e.g., `huatuo.jsonl`).
  - `--input_key`: The column name for the input text in your data file.
  - `--output_path`: The file path where the inference results will be saved.
  - `--label_names`: The names of the labels, listed in order.
  - `--batch_size`: The batch size for inference (sourced from the basic configs).
  - `--max_length`: The maximum sequence length for the input text (sourced from the basic configs).