

# Example use

BATCH_FILES=(
    "batch_0"
)
MODELS=("qwen-3-0.6b")

# Process each model and dataset combination
for MODEL in "${MODELS[@]}"
do
    for BATCH_FILE in "${BATCH_FILES[@]}"
    do
        echo "Processing model: $MODEL, batch: $BATCH_FILE"
        
        python -m step2_cache_assistant \
            --model $MODEL \
            --dataset custom \
            --cache_features 0 \
            --early_decode 1 \
            --custom_file ./results/traces/${MODEL}_synthetic1_math_score1_uniquep_shortest/${BATCH_FILE}.pickle \
            --custom_name $BATCH_FILE \
            --save_path ./results/early_decode/traces/${MODEL}_synthetic1_math_score1_uniquep_shortest/
    done
done

