import os
import argparse
import json
import random
import jsonlines
import numpy as np

def load_jsonl(file_path):
    """
    Load a jsonl file.
    """
    with open(file_path, 'r') as f:
        return [json.loads(line) for line in f]

def random_select_data(data, seed=42, keep_ratio=0.5, keep_num=None):
    """
    Randomly select data from the dataset.
    """
    random.seed(seed)
    if keep_num is not None:
        select_num = keep_num
    else:
        select_num = int(len(data) * keep_ratio)
    selected_data = random.sample(data, select_num)
    return selected_data

def score_based_select_data(data, score_key, keep_ratio=0.5, show_scores=False):
    """
    Select data with top-k scores based on the given score key.
    Current score keys: 'influence', 'knowledge', 'reasoning', 'overall'
    """
    sorted_data = sorted(data, key=lambda x: x[score_key], reverse=True)
    select_num = int(len(data) * keep_ratio)
    selected_data = sorted_data[:select_num]
    
    if show_scores:
        for item in selected_data:
            print(f"{score_key.capitalize()}: {item[score_key]}")
    
    return selected_data

def influence_select_data(data, keep_ratio=0.5):
    """
    Select data with top-k influence scores.
    """
    return score_based_select_data(data, 'influence', keep_ratio, show_scores=True)

def knowledge_select_data(data, keep_ratio=0.5):
    """
    Select data with top-k knowledge scores.
    """
    return score_based_select_data(data, 'knowledge', keep_ratio)

def reasoning_select_data(data, keep_ratio=0.5):    
    """
    Select data with top-k reasoning scores.
    """
    return score_based_select_data(data, 'reasoning', keep_ratio)

def overall_select_data(data, keep_ratio=0.5):
    """
    Select data with top-k overall scores.
    """
    return score_based_select_data(data, 'overall', keep_ratio, show_scores=True)

def qi_select_data(data, quality_threshold=3, quality_key='overall', keep_ratio=0.5, single_quadrant=None):
    """
    Select data based on Quality-Influence strategy.

    Args:
        data (list): A list of dictionaries, where each dictionary represents a data item.
        quality_threshold (int): The threshold to distinguish high/low quality.
        quality_key (str): The key in the dictionary for the quality score.
        keep_ratio (float): The ratio of data to keep.
        single_quadrant (str, optional): If specified, selects data only from this quadrant. 
                                         Valid options: "HH", "HL", "LH", "LL". Defaults to None.
    
    Returns:
        list: The selected data.
    """
    if not data:
        return []
        
    target_num = int(len(data) * keep_ratio)
    selected_data = []
    
    influence_scores = [item['influence'] for item in data]
    median_influence = np.median(influence_scores)
    
    high_quality_high_influence = [item for item in data 
                                   if int(item[quality_key]) >= quality_threshold and item['influence'] >= median_influence]
    high_quality_low_influence = [item for item in data 
                                  if int(item[quality_key]) >= quality_threshold and item['influence'] < median_influence]
    low_quality_high_influence = [item for item in data 
                                  if int(item[quality_key]) < quality_threshold and item['influence'] >= median_influence]
    low_quality_low_influence = [item for item in data 
                                 if int(item[quality_key]) < quality_threshold and item['influence'] < median_influence]

    print(f"Four quadrants distribution:")
    print(f"  High Quality + High Influence (HH): {len(high_quality_high_influence)} samples")
    print(f"  High Quality + Low Influence (HL): {len(high_quality_low_influence)} samples")
    print(f"  Low Quality + High Influence (LH): {len(low_quality_high_influence)} samples")
    print(f"  Low Quality + Low Influence (LL): {len(low_quality_low_influence)} samples")
    print(f"  Quality threshold: {quality_threshold}, Influence median: {median_influence:.4f}")
    print("-" * 20)

    quadrant_map = {
        "Q1": (high_quality_high_influence, "High Quality + High Influence"),
        "Q3": (high_quality_low_influence, "High Quality + Low Influence"),
        "Q2": (low_quality_high_influence, "Low Quality + High Influence"),
        "Q4": (low_quality_low_influence, "Low Quality + Low Influence")
    }

    if single_quadrant:
        if single_quadrant not in quadrant_map:
            raise ValueError(f"Invalid single_quadrant value '{single_quadrant}'. Must be one of {list(quadrant_map.keys())}")
        
        quadrant_data, quadrant_name = quadrant_map[single_quadrant]
        print(f"Selecting ONLY from the '{quadrant_name}' quadrant.")
        
        sorted_quadrant = sorted(quadrant_data, key=lambda x: x['influence'], reverse=True)
        
        take_num = min(target_num, len(sorted_quadrant))
        selected_data = sorted_quadrant[:take_num]
        
        print(f"  Selected {len(selected_data)} samples from: {quadrant_name}")
        return selected_data

    print("Selecting from all quadrants based on priority...")
    priority_order = ["Q1", "Q2", "Q3", "Q4"] 
    
    for quad_key in priority_order:
        if len(selected_data) >= target_num:
            break
            
        quadrant_data, quadrant_name = quadrant_map[quad_key]
        
        if not quadrant_data:
            continue
            
        remaining_slots = target_num - len(selected_data)
        
        sorted_quadrant = sorted(quadrant_data, key=lambda x: x['influence'], reverse=True)
        
        take_num = min(remaining_slots, len(sorted_quadrant))
        selected_from_quadrant = sorted_quadrant[:take_num]
        selected_data.extend(selected_from_quadrant)
        
        print(f"  Selected {take_num} samples from: {quadrant_name}")
    
    return selected_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--output_path', type=str, required=True)
    parser.add_argument('--select_type', type=str, default='random')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--keep_ratio', type=float, default=0.5)
    parser.add_argument('--keep_num', type=int, default=100)
    parser.add_argument('--quality_threshold', type=float, default=3.0, help='Quality threshold for QI selection')
    parser.add_argument('--quality_key', type=str, default='overall', help='Quality key for QI selection')
    parser.add_argument('--single_quadrant', type=str, default=None, help='Only select from a single quadrant, choices: q1, q2, q3, q4')
    args = parser.parse_args()

    data = load_jsonl(args.data_path)
    print(f"Loaded {len(data)} data points from {args.data_path}")
    
    if args.select_type == 'random':
        selected_data = random_select_data(data, args.seed, keep_ratio=args.keep_ratio)
    elif args.select_type == 'random_num':
        selected_data = random_select_data(data, args.seed, keep_num=args.keep_num)
    elif args.select_type == 'influence':
        selected_data = influence_select_data(data, args.keep_ratio)
    elif args.select_type == 'knowledge':
        selected_data = knowledge_select_data(data, args.keep_ratio)
    elif args.select_type == 'reasoning':
        selected_data = reasoning_select_data(data, args.keep_ratio)
    elif args.select_type == 'overall':
        selected_data = overall_select_data(data, args.keep_ratio)
    elif args.select_type == 'qi':
        selected_data = qi_select_data(data, args.quality_threshold, args.quality_key, args.keep_ratio, args.single_quadrant)
    else:
        raise ValueError(f"Unknown select_type: {args.select_type}")

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with jsonlines.open(args.output_path, mode='w') as writer:
        writer.write_all(selected_data)
    print(f"Selected {len(selected_data)} data points from {args.data_path} and saved to {args.output_path}")

if __name__ == '__main__':
    main()