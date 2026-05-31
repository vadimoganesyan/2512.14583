# Generate measurement trajectories
#python3 run.py --dataset_id run0 --simulate 1 --dataset_num_samples 10 --simulator_num_steps 100 --simulator_epsilon 0.01 --simulator_paulis XYZ --simulator_init_state 0
#python3 run.py --dataset_id run1 --simulate 1 --dataset_num_samples 10 --simulator_num_steps 100 --simulator_epsilon 0.1 --simulator_paulis XYZ --simulator_init_state 0
#python3 run.py --dataset_id run2 --simulate 1 --dataset_num_samples 10 --simulator_num_steps 100 --simulator_epsilon 0.2 --simulator_paulis XYZ --simulator_init_state 0

# Compute trajectory probabilities and MI
python3 run.py --dataset_id mi_run0 --simulate 1 --eval 1 --dataset_num_samples 10 --simulator_num_steps 100 --simulator_epsilon 0.01 --simulator_paulis XYZ --simulator_init_state random
python3 run.py --dataset_id mi_run1 --simulate 1 --eval 1 --dataset_num_samples 10 --simulator_num_steps 100 --simulator_epsilon 0.1 --simulator_paulis XYZ --simulator_init_state random
python3 run.py --dataset_id mi_run2 --simulate 1 --eval 1 --dataset_num_samples 10 --simulator_num_steps 100 --simulator_epsilon 0.2 --simulator_paulis XYZ --simulator_init_state random
# Can also specify dataset path directly for evaluation
#python3 run.py --eval 1 --dataset_path data/run0_exp_paulisXYZ_fieldNone_seed0

# Plot MI results
python3 run.py --plot_mi_dir results