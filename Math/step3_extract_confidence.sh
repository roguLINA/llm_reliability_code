

# Define paths, adjust as needed
ED_PATH="./results/early_decode/traces/qwen-3-0.6b_synthetic1_math_score1_uniquep_shortest/"  # Adjust this path as needed

COVERAGE_FILE="None"

OUTPUT_PATH="./results/confidence/extract_confidence/qwen-3-8b_synthetic1_math_score1_uniquep_shortest"


SELECT_FILES=("batch_0")

# Perform extractions

for SELECT_FILE in "${SELECT_FILES[@]}"
do
    python -m step3_extract_confidence \
        --ed_path ${ED_PATH}/${SELECT_FILE}/ \
        --coverage_file $COVERAGE_FILE \
        --top_k 1 \
        --max_samples_per_batch 20 \
        --output_path ${OUTPUT_PATH}/train/top1/${SELECT_FILE}/
done
