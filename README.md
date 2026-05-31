# reading-qubits-with-sequential-weak-measurements

Codebase for Reading Qubits with Sequential Weak Measurements: Limits of Information Extraction (https://arxiv.org/pdf/2512.14583)

## Setup

Install requirements

` pip install -r requirements.txt`

## Simulating weak measurement trajectories

To simulate weak measurement trajectories use `run.py` and setting command line args to specify the measurement scheme. For example,

`
python3 run.py --dataset_id run0 --simulate 1 --dataset_num_samples 10 --simulator_num_steps 100 --simulator_epsilon 0.01 --simulator_paulis XYZ --simulator_init_state 0
`

## Estimating mutual information

To estimate the mutual information between the intial state distribution and measurement trajectories use `run.py` and setting command line args to specify the measurement scheme. For example,

`
python3 run.py --dataset_id mi_run0 --simulate 1 --eval 1 --dataset_num_samples 10 --simulator_num_steps 100 --simulator_epsilon 0.01 --simulator_paulis XYZ --simulator_init_state random
`



