#!/bin/bash
#SBATCH --job-name=project3
#SBATCH --time=01:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

# Runs one of the Project 3 scripts on a GPU node. Submit from anywhere, e.g.:
#   sbatch projects/project3/jobs/run.sh generate.py --instruction_type few-shot
#   sbatch --time=02:00:00 projects/project3/jobs/run.sh fine_tuning.py --fold 0
# Everything after the script name is passed to the script. See project3.ipynb for all the commands.

date '+[%H:%M:%S-%d/%m/%y]'

# Change these to where the repository and its virtual environment are on Snellius
PROJECT_HOME=${HOME}/nlp1-rosa-nordin

# If you created .venv with a Python from `module load`, load the same modules here (see `module avail Python`):
# module load 2025
# module load Python/<the version you used>
source ${PROJECT_HOME}/.venv/bin/activate

# If your home quota fills up, keep the Hugging Face models (and NLTK data) somewhere bigger, e.g.:
# export HF_HOME=/projects/0/<your project>/<you>/hf_cache
# export NLTK_DATA=/projects/0/<your project>/<you>/nltk_data

cd ${PROJECT_HOME}
SCRIPT=$1
shift
echo "Running ${SCRIPT} $@"
python3 projects/project3/${SCRIPT} "$@"

date '+[%H:%M:%S-%d/%m/%y]'
