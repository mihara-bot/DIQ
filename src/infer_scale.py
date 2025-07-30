import os
import argparse
import json
import jsonlines
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
import logging
from tqdm import tqdm
from pathlib import Path

from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import DataCollatorWithPadding

from utils import set_random_seed, preprocess_function

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def setup_distributed():
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
        
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
        torch.cuda.set_device(local_rank)
        
        return rank, world_size, local_rank
    else:
        # single gpu
        return 0, 1, 0

def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()

def load_inference_data(data_path, input_key='question'):
    data = []
    if data_path.endswith('.jsonl'):
        with jsonlines.open(data_path) as f:
            for idx, line in enumerate(f):
                item = {}
                for k, v in line.items():
                    item[k] = v
                
                if not item.get(input_key):
                    raise ValueError(f"Input key {input_key} not found in data")
                
                if 'id' not in item:
                    item['id'] = idx
                
                data.append(item)
    elif data_path.endswith('.json'):
        with open(data_path, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
            if isinstance(json_data, list):
                for idx, line in enumerate(json_data):
                    item = {}
                    for k, v in line.items():
                        item[k] = v
                    
                    if not item.get(input_key):
                        raise ValueError(f"Input key {input_key} not found in data")
                    
                    if 'id' not in item:
                        item['id'] = idx
                    
                    
                    data.append(item)
            else:
                raise ValueError("JSON file should contain a list of items")
    else:
        raise ValueError("Unsupported file format. Please use .jsonl or .json")
    
    return data

def create_inference_dataset(data, tokenizer, max_length=512, input_key='question'):
    for idx, item in enumerate(data):
        for key, value in item.items():
            if key != 'id' and value is not None:
                item[key] = str(value)
        item['__original_index__'] = idx
    
    dataset = Dataset.from_list(data)
    
    tokenized_dataset = dataset.map(
        preprocess_function,
        batched=True,
        fn_kwargs={'tokenizer': tokenizer, 'max_length': max_length, 'input_key': input_key},
        num_proc=min(8, os.cpu_count()),
        load_from_cache_file=False,
        remove_columns=[col for col in dataset.column_names if col not in ['__original_index__']]
    )
    
    return tokenized_dataset

def inference_batch(model, batch, device):
    model.eval()
    with torch.no_grad():
        # Extract original indices before moving to device
        original_indices = batch.pop('__original_index__', None)
        
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        
        outputs = model(**batch)
        logits = outputs.logits
        
        predictions = torch.argmax(logits, dim=-1)
        probabilities = torch.softmax(logits, dim=-1)
        
        return {
            'original_indices': original_indices,
            'predictions': predictions.cpu().numpy(),
            'probabilities': probabilities.cpu().numpy(),
            'logits': logits.cpu().numpy()
        }

def collect_results_from_all_ranks(results, rank, world_size):
    if world_size == 1:
        return results
    
    if rank == 0:
        all_results = [None] * world_size
        dist.gather_object(results, all_results, dst=0)
    else:
        dist.gather_object(results, None, dst=0)
        return None
        
    if rank == 0:
        merged_results = {
            'original_indices': [],
            'predictions': [],
            'probabilities': [],
            'logits': []
        }
        
        for result in all_results:
            if result['original_indices']:
                merged_results['original_indices'].extend(result['original_indices'])
            merged_results['predictions'].extend(result['predictions'])
            merged_results['probabilities'].extend(result['probabilities'])
            merged_results['logits'].extend(result['logits'])
        
        return merged_results
    else:
        return None

def save_results(results, output_path, original_data, label_names=None):
    if results is None:
        return

    # Trim padded results if necessary
    num_original_samples = len(original_data)
    if len(results['predictions']) > num_original_samples:
        logging.info(f"Trimming results from {len(results['predictions'])} to {num_original_samples} to match original data size.")
        # Create a mapping from original_index to the first-seen result index
        seen_indices = {}
        unique_result_indices = []
        for i, original_idx in enumerate(results['original_indices']):
            if original_idx not in seen_indices:
                seen_indices[original_idx] = i
                unique_result_indices.append(i)

        # Filter results to keep only unique ones, preserving order
        results['original_indices'] = [results['original_indices'][i] for i in unique_result_indices]
        results['predictions'] = [results['predictions'][i] for i in unique_result_indices]
        results['probabilities'] = [results['probabilities'][i] for i in unique_result_indices]
        results['logits'] = [results['logits'][i] for i in unique_result_indices]
    
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_data = []
    
    for i, (pred, prob, logit) in enumerate(zip(results['predictions'], results['probabilities'], results['logits'])):

        # Python format 
        pred_int = int(pred.item()) if hasattr(pred, 'item') else int(pred)
        prob_list = prob.tolist() if hasattr(prob, 'tolist') else prob
        logit_list = logit.tolist() if hasattr(logit, 'tolist') else logit
        
        if results['original_indices'] and i < len(results['original_indices']):
            original_idx = results['original_indices'][i]
            if original_idx < len(original_data):
                item_id = original_data[original_idx].get('id', original_idx)
            else:
                item_id = original_idx
        else:
            item_id = i
        
        item = {
            'id': item_id,
            'prediction': pred_int,
            'probabilities': prob_list,
            'logits': logit_list
        }
        
        # Add label names
        if label_names and pred_int < len(label_names):
            item['predicted_score'] = str(label_names[pred_int])
            item['label_probabilities'] = {str(label_names[j]): float(prob_list[j]) for j in range(len(label_names))}
        
        # Add original data using correct index
        if results['original_indices'] and i < len(results['original_indices']):
            original_idx = results['original_indices'][i]
            if original_idx < len(original_data):
                for k, v in original_data[original_idx].items():
                    if k not in item:
                        # Ensure all values are JSON serializable
                        if hasattr(v, 'item'):  # numpy scalar
                            item[k] = v.item()
                        elif isinstance(v, (np.integer, np.floating)):
                            item[k] = v.item()
                        elif isinstance(v, np.ndarray):
                            item[k] = v.tolist()
                        else:
                            item[k] = v
        
        output_data.append(item)
    
    # Save results
    with jsonlines.open(output_path, 'w') as f:
        for item in output_data:
            f.write(item)
    
    logging.info(f"Results saved to {output_path}")

def parse_args():
    parser = argparse.ArgumentParser(description='Multi-GPU BERT Classifier Inference')
    parser.add_argument('--model_path', type=str, required=True, 
                       help='Path to the trained model checkpoint')
    parser.add_argument('--data_path', type=str, required=True,
                       help='Path to the input data file (.jsonl or .json)')
    parser.add_argument('--output_path', type=str, required=True,
                       help='Path to save the inference results (.jsonl)')
    parser.add_argument('--input_key', type=str, default='question',
                       help='Input key in the data (default: question)')
    parser.add_argument('--max_length', type=int, default=512,
                       help='Maximum sequence length (default: 512)')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size per GPU (default: 32)')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers (default: 4)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')
    parser.add_argument('--label_names', type=str, nargs='+', 
                       default=['1', '2', '3', '4', '5'],
                       help='Label names for output (default: 1 2 3 4 5)')
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Setup distributed environment
    rank, world_size, local_rank = setup_distributed()
    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
    
    # Print parameters (only on rank 0)
    if rank == 0:
        logging.info("=== Multi-GPU BERT Classifier Inference ===")
        logging.info(f"World Size: {world_size}")
        logging.info(f"Using device: {device}")
        logging.info("Arguments:")
        for k, v in sorted(vars(args).items()):
            logging.info(f"  {k} = {v}")
    
    # Set random seed
    set_random_seed(args.seed)
    
    try:
        # Load data (all ranks need to load)
        if rank == 0:
            logging.info(f"Loading data from {args.data_path}")
        
        original_data = load_inference_data(args.data_path, args.input_key)
        
        if rank == 0:
            logging.info(f"Loaded {len(original_data)} samples")
        
        # Load model and tokenizer
        if rank == 0:
            logging.info(f"Loading model from {args.model_path}")
        
        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        model = AutoModelForSequenceClassification.from_pretrained(args.model_path)
        model = model.to(device)
        
        # If multi-gpu, wrap model
        if world_size > 1:
            model = DDP(model, device_ids=[local_rank], output_device=local_rank)
        
        # Create dataset
        dataset = create_inference_dataset(original_data, tokenizer, args.max_length, args.input_key)
        
        # Create data loader
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, drop_last=False) if world_size > 1 else None
        
        # Custom collate function to handle __original_index__ field
        def custom_collate_fn(batch):
            # Extract original indices
            original_indices = [item.pop('__original_index__') for item in batch]
            
            # Use standard DataCollator for tokenized fields
            data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
            collated_batch = data_collator(batch)
            
            # Add original indices back as regular list (not tensor)
            collated_batch['__original_index__'] = original_indices
            
            return collated_batch
        
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            sampler=sampler,
            collate_fn=custom_collate_fn,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=False  
        )
        
        if rank == 0:
            logging.info("Starting inference...")
        
        all_results = {
            'original_indices': [],
            'predictions': [],
            'probabilities': [],
            'logits': []
        }
        
        # Use tqdm to display progress (only on rank 0)
        if rank == 0:
            dataloader = tqdm(dataloader, desc="Inference Progress")
        
        for batch in dataloader:
            batch_results = inference_batch(model, batch, device)
            
            if batch_results['original_indices'] is not None:
                all_results['original_indices'].extend(batch_results['original_indices'])
            all_results['predictions'].extend(batch_results['predictions'])
            all_results['probabilities'].extend(batch_results['probabilities'])
            all_results['logits'].extend(batch_results['logits'])
        
        # Wait for all ranks to complete
        if world_size > 1:
            dist.barrier()
        
        # Collect results from all ranks
        merged_results = collect_results_from_all_ranks(all_results, rank, world_size)
        
        # Save results
        if rank == 0:
            logging.info("Saving results...")
            save_results(merged_results, args.output_path, original_data, args.label_names)
            logging.info("Inference completed successfully!")
    
    except Exception as e:
        logging.error(f"Error during inference: {str(e)}")
        raise
    
    finally:
        # Clean up distributed environment
        cleanup_distributed()

if __name__ == "__main__":
    main()