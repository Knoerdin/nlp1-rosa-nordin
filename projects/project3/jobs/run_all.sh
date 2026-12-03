#!/bin/bash
# Submit every Project 3 job at once. Jobs that need another job's output wait for it (sbatch --dependency).
# Run from anywhere on Snellius:
#     bash projects/project3/jobs/run_all.sh
# Each line below is one GPU job (via jobs/run.sh); comment out what you don't need.
# Follow them with `squeue -u $USER`; logs go to projects/project3/jobs/logs/<job name>-<job id>.out.
#
# --time is a maximum: you are only charged for what a job actually uses, but a job that hits its limit is killed.
set -euo pipefail
cd "$(dirname "$0")/../../.."          # repository root
mkdir -p projects/project3/jobs/logs

RUN=projects/project3/jobs/run.sh
D=projects/project3/data
P=projects/project3/predictions

submit() {   # submit <job name> <time> <script> <script args...>  -> prints the job id
    local name=$1 time=$2; shift 2
    sbatch --parsable ${DEPENDENCY:+--dependency=$DEPENDENCY} --job-name="$name" --time="$time" \
        --output="projects/project3/jobs/logs/%x-%j.out" "$RUN" "$@"
}

# ---- 1. In-distribution prompting, all 5 folds (question 1)
DEPENDENCY=""
submit 0shot              02:00:00 generate.py --instruction_type 0-shot
submit fewshot            04:00:00 generate.py --instruction_type few-shot
#   number, order and choice of the examples
submit fewshot-k3         08:00:00 generate.py --instruction_type few-shot --num_examples_per_class 3 --tag k3
submit fewshot-shuffled   04:00:00 generate.py --instruction_type few-shot --example_order shuffled --tag shuffled
submit fewshot-seed1      04:00:00 generate.py --instruction_type few-shot --seed 1 --tag seed1
#   sampling instead of greedy decoding
submit 0shot-t0.7         02:00:00 generate.py --instruction_type 0-shot --decoding sample --temperature 0.7 --tag t0.7
#   other instructions (common.INSTRUCTIONS)
submit 0shot-minimal      02:00:00 generate.py --instruction_type 0-shot --instruction minimal
submit 0shot-definitions  03:00:00 generate.py --instruction_type 0-shot --instruction definitions
#   another model family of similar size (Llama is gated: accept its license on Hugging Face + `huggingface-cli login`)
submit llama-0shot        04:00:00 generate.py --instruction_type 0-shot --model_name llama-1b-instruct

# ---- 2. LoRA fine-tuning (question 2): default (r=8) and a bigger rank, one adapter per fold
FT=$(submit ft            08:00:00 fine_tuning.py)
FT16=$(submit ft-r16      08:00:00 fine_tuning.py --r 16 --lora_alpha 32 --output_dir projects/project3/lora-models-r16)
DEPENDENCY="afterok:$FT"
submit ft-0shot           02:00:00 generate.py --instruction_type 0-shot --adapter_path projects/project3/lora-models
DEPENDENCY="afterok:$FT16"
submit ft-r16-0shot       02:00:00 generate.py --instruction_type 0-shot --adapter_path projects/project3/lora-models-r16 --tag r16

# ---- 3. Out-of-distribution: tweets (question 4)
OOD="--input_path $D/ood_set.pkl --output_path $P/ood"
DEPENDENCY=""
submit ood-0shot          01:00:00 generate.py --instruction_type 0-shot $OOD
submit ood-fewshot        02:00:00 generate.py --instruction_type few-shot $OOD --examples_path $D/cross_validation_sets.pkl
DEPENDENCY="afterok:$FT"
submit ood-ft             01:00:00 generate.py --instruction_type 0-shot $OOD --adapter_path projects/project3/lora-models --fold 0

# ---- 4. Typos, fold 0 (question 4, our own stress test)
TYPOS="--input_path $D/typos_set.pkl --output_path $P/typos --fold 0"
DEPENDENCY=""
submit typos-0shot        01:00:00 generate.py --instruction_type 0-shot $TYPOS
submit typos-fewshot      02:00:00 generate.py --instruction_type few-shot $TYPOS
DEPENDENCY="afterok:$FT"
submit typos-ft           01:00:00 generate.py --instruction_type 0-shot $TYPOS --adapter_path projects/project3/lora-models

# ---- 5. Paraphrases, fold 0 (question 4): DIPPER first, then every model on the paraphrases
DEPENDENCY=""
PARA=$(submit paraphrase  05:00:00 paraphrase.py --fold 0)
PARAS="--input_path $D/paraphrases/DipperParaphraser/0/paraphrases_for_generation.pkl --output_path $P/paraphrases --fold 0"
DEPENDENCY="afterok:$PARA"
submit para-0shot         01:00:00 generate.py --instruction_type 0-shot $PARAS
submit para-fewshot       01:00:00 generate.py --instruction_type few-shot $PARAS
DEPENDENCY="afterok:$PARA:$FT"
submit para-ft            01:00:00 generate.py --instruction_type 0-shot $PARAS --adapter_path projects/project3/lora-models

# ---- 6. Projects 1 & 2 models on everything (question 3 and 4); after the paraphrases so they predict those too
DEPENDENCY="afterok:$PARA"
submit baselines          03:00:00 baselines.py

echo "All jobs submitted. squeue -u \$USER shows them; dependent jobs wait in state (Dependency)."
