# Basic configs

NUM_GPUS=8
DEFAULT_BATCH_SIZE=256
DEFAULT_MAX_LENGTH=512  
DATASET=ultramedical

# 1.Train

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

# 2.Infer

torchrun --nproc_per_node=$NUM_GPUS infer_scale.py \
    --batch_size $DEFAULT_BATCH_SIZE \
    --max_length $DEFAULT_MAX_LENGTH \
    --model_path output_classifier_path \
    --data_path data_path_to_infer \
    --input_key question \
    --output_path save_path \
    --label_names 1 2 3 4 5