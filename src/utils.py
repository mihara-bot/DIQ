import os
import random
import logging
import numpy as np
import torch
import jsonlines
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

METRIC_NAME = 'macro'

def set_random_seed(seed):
    if seed is not None:
        assert seed > 0
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.enabled = True # False
        torch.backends.cuda.matmul.allow_tf32 = False # if set it to True will be much faster but not accurate

def read_task_data(data_folder, choices=['train', 'val', 'test'], label_key='difficulty'):
    data_dict = {}
    for choice in choices:
        data_path = os.path.join(data_folder, f'{choice}.jsonl')
        with jsonlines.open(data_path) as f:
            data = [l for l in f]
        data = [{'label': int(item[label_key]), **{k:v for k,v in item.items()}}  for item in data]
        if choice == 'train':
            random.shuffle(data)
        data_dict[choice] = data
    return data_dict

def read_regression_data(data_folder, choices=['train', 'val', 'test'], label_key='influence_score'):
    data_dict = {}
    for choice in choices:
        data_path = os.path.join(data_folder, f'{choice}.jsonl')
        with open(data_path, 'r', encoding='utf-8') as f:
            data = [eval(line.strip()) for line in f]
        
        processed_data = []
        for item in data:
            if label_key in item:
                try:
                    item['label'] = float(item[label_key])
                except (ValueError, TypeError):
                    logging.warning(f"Invalid {label_key} value: {item[label_key]}, skipping this item")
                    continue
            
            for key, value in item.items():
                if key != 'label' and value is not None:
                    item[key] = str(value)
            
            processed_data.append(item)
        
        if choice == 'train':
            random.shuffle(processed_data)
        data_dict[choice] = processed_data
    return data_dict

def preprocess_function(examples, tokenizer, max_length=8192, input_key='question'):
    if isinstance(input_key, str) and ',' in input_key:
        input_keys = [key.strip() for key in input_key.split(',')]
    else:
        input_keys = [input_key]
    
    concatenated_texts = []
    for i in range(len(examples[input_keys[0]])):
        text_parts = []
        for key in input_keys:
            if key in examples and examples[key][i] is not None:
                text_parts.append(str(examples[key][i]))
        concatenated_texts.append(' '.join(text_parts))
    
    result = tokenizer(
        concatenated_texts,
        truncation=True,
        max_length=max_length,
        padding=False,  
        return_tensors=None  
    )
    return result

def compute_metrics(eval_preds):
    logits, labels = eval_preds
    predictions = np.argmax(logits, axis=-1)
    accuracy = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average=METRIC_NAME)
    precision = precision_score(labels, predictions, average=METRIC_NAME)
    recall = recall_score(labels, predictions, average=METRIC_NAME)
    result = {
        'accuracy': accuracy,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }
    return result