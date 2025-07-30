# 1.Random

python src/select_data.py \
    --data_path your_data_path \
    --output_path your_output_path \
    --select_type random \
    --seed 42 \
    --keep_ratio 0.5

# 2.DIQ

RATIOS=(0.01 0.1 0.5)
RATIO_PERCENTS=(1 10 50)
for i in ${!RATIOS[@]}; do
    python src/select_data.py \
        --data_path your_data_path \
        --output_path your_output_path \
        --select_type qi \
        --quality_threshold 3 \
        --quality_key overall \
        --seed 42 \
        --keep_ratio ${RATIOS[$i]} 
done

# Additional: select from single quadrant

RATIOS=(0.01 0.1 0.5)
RATIO_PERCENTS=(1 10 50)
for i in ${!RATIOS[@]}; do
    python src/select_data.py \
        --data_path your_data_path \
        --output_path your_output_path \
        --select_type qi \
        --quality_threshold 3 \
        --quality_key overall \
        --seed 42 \
        --keep_ratio ${RATIOS[$i]} \
        --single_quadrant Q2
done