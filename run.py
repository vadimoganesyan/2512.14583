import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path

from qutip import sigmax, sigmay, sigmaz, expect, Qobj, basis
from qutip.measurement import measure

# -----------------------------------------------------
#   HELPER FUNCTIONS FOR SIMULATION AND MI EVALUATION
# -----------------------------------------------------

def get_measurement_operators(paulis="XYZ", epsilon=0.1, magnetic_field_strength=None):
    """ Generates the measurement operators for the given measurement scheme (Paulies, epsilon, magnetic field strength, etc.)
    """
    assert all([pauli in ['X','Y','Z'] for pauli in paulis]), "Only Pauli X, Y, Z projectors are supported"
    norm_factor = 1/np.sqrt(len(paulis)) # Normalizing factor for measurement operators
    
    measure_ops = []
    # Get the weak measurement operators for each Pauli operator
    for pauli in paulis:
        pauli_mat = sigmax() if pauli == "X" else sigmay() if pauli == "Y" else sigmaz()
        pauli_projectors = [ket.proj() for ket in pauli_mat.eigenstates(sort='high')[1]]

        # Generate weak measurement operators
        plus_operator = norm_factor * (((1/2)*(1+np.tanh(epsilon)))**(1/2) * pauli_projectors[0] + ((1/2)*(1+np.tanh(-epsilon)))**(1/2) * pauli_projectors[1])
        minus_operator = norm_factor * (((1/2)*(1+np.tanh(-epsilon)))**(1/2) * pauli_projectors[0] + ((1/2)*(1+np.tanh(epsilon)))**(1/2) * pauli_projectors[1])

        # Optionally include magnetic field strength in evolution
        if magnetic_field_strength is not None:
            plus_operator = plus_operator * (-1j * magnetic_field_strength * 0.5 * sigmax()).expm()
            minus_operator = minus_operator * (-1j * magnetic_field_strength * 0.5 * sigmax()).expm()
            
        measure_ops.extend([plus_operator, minus_operator])

    return measure_ops

def get_measurement_trajectories(num_samples, steps, paulis="XYZ", epsilon=0.1, magnetic_field_strength=None, init_state=0):
    """ Generates a history of weak measurements from an initial given state.
    """
    trajectories = []
    measurement_operators = get_measurement_operators(paulis, epsilon, magnetic_field_strength)

    # Get measurement trajctories
    for i in range(num_samples):
        trajectory = []
        state = basis(2, init_state) if isinstance(init_state, int) else basis(2, init_state[i])
        for _ in range(steps):
            measured_value, measured_state = measure(state, measurement_operators)
            state = measured_state
            trajectory.append(measured_value)
        trajectories.append(trajectory)

    return trajectories

def get_trajectory_probabilities(trajectories, paulis="XYZ", epsilon=0.1, magnetic_field_strength=None, init_state=0):
    """ Generates the trajectory operator(s) for the given trajectory and measurement scheme.
    """
    # Batching for compatibility
    if trajectories.ndim == 1:
        trajectories = trajectories[None, :]
    measurement_operators = get_measurement_operators(paulis, epsilon, magnetic_field_strength)
    trajectory_operators_batch =  np.array(measurement_operators)[trajectories[:,::-1]] # Ordered from last to first operators

    # Get the trajectory operators
    if len(trajectory_operators_batch[0]) != 1:
        ops = np.einsum('lij,ljk->lik', trajectory_operators_batch[:,0], trajectory_operators_batch[:,1]) 
        for i in range(2, len(trajectory_operators_batch[0])):
            ops = np.einsum('lij,ljk->lik', ops, trajectory_operators_batch[:,i]) 
    else:
        ops = trajectory_operators_batch[:,0]
    
    # Compute probabilities
    init_state = basis(2, init_state)
    probs = np.array([expect( Qobj(trajectory_op.T.conj() @ trajectory_op), init_state) for trajectory_op in np.array(ops)])  # Floating point error for trajectory lengths > ~400
    return probs

def compute_mutual_information_from_samples(trajectories, paulis="XYZ", epsilon=0.1, magnetic_field_strength=None):
    """ Compute the mutual information between inital uniformally random spins states (0/1) and measurment trajectories.
    """
    num_samples = len(trajectories)

    # Distributions
    # Initial state distribution
    state_dist = 2**(-1)*np.ones(2**1)
    # Initialize approximate measurement prior
    measure_prior = (1/num_samples)*np.ones(num_samples)
    # Initialize approximate state conditioned distribution
    state_measure_probs = np.vstack([ get_trajectory_probabilities(trajectories, paulis=paulis, epsilon=epsilon, magnetic_field_strength=magnetic_field_strength, init_state=state) for state in [0, 1] ])
    norm = state_measure_probs.sum(axis=0)
    norm[ norm != 0 ] = 1/norm[ norm != 0 ] # Hack for not dividing by zero
    state_cond_dist = state_measure_probs*norm

    # Measurement mutual information
    state_measure_MI = entropy(state_dist) - conditional_entropy(measure_prior, state_cond_dist)
    return state_measure_MI

def entropy(probs):
    """ Compute entropy of discrete distribution
    """
    plogp = np.array(probs) * np.log2(np.array(probs))
    plogp[np.array(probs) == 0] = 0    # Hack for nan from 0*log(0)
    return -np.sum( plogp, axis=0) # Sum over random events (first axis)

def conditional_entropy(prior, cond_probs):
    """ Compute conditional entropy of discrete distribution
    """
    return np.sum( np.array(prior) * entropy(cond_probs) )
    
def get_parser():
    # Arguments
    parser = argparse.ArgumentParser()

    # Initialization
    parser.add_argument('--simulate', type=int, default=0, help="Simulate measurement trajectories and save data")
    parser.add_argument('--eval', type=int, default=0, help="Compute mutual information from simulated data and save results")

    # Data args
    parser.add_argument('--dataset_id', type=str, default='exp')
    parser.add_argument('--dataset_num_samples', type=int, default=None)
    parser.add_argument('--simulator_num_steps', type=int, default=None)
    parser.add_argument('--simulator_epsilon', type=float, default=None)
    parser.add_argument('--simulator_paulis', type=str, default='XYZ')
    parser.add_argument('--simulator_magnetic_field_strength', type=float, default=None)
    parser.add_argument('--simulator_init_state', type=str, default='0', choices=['0', '1', 'random'], help="Initial state for simulation, either 0, 1, or random")
    parser.add_argument('--dataset_path', type=str, default=None, help="Path to dataset for evaluation")

    # MI plotting args
    parser.add_argument('--plot_mi_dir', type=str, default=None, help="Path to directory with mutual information data for plotting, i.e results")

    # Logging
    parser.add_argument('--seeds', type=int, nargs="*", default=[0], help='seeds')

    return parser

def set_seed(seed):
    # Make as reproducible as possible.
    print('setting seed', seed)
    np.random.seed(seed)

# ---------------------------------------------------------------------
#   Generate measurement trajectorires and compute mutual information
# ---------------------------------------------------------------------

if __name__ == '__main__':
    args = get_parser().parse_args()

    # Generate measurement trajectory data
    if args.simulate:
        print('Simulating data')
        for seed in args.seeds:
            set_seed(seed)
            if args.simulator_init_state == 'random':
                init_state = np.random.choice([0,1], args.dataset_num_samples, replace=True) # Sample initial states uniformly
            else:
                init_state = int(args.simulator_init_state)

            trajectories = get_measurement_trajectories(    num_samples=args.dataset_num_samples, 
                                                            steps=args.simulator_num_steps, 
                                                            paulis=args.simulator_paulis,
                                                            epsilon=args.simulator_epsilon,
                                                            magnetic_field_strength=args.simulator_magnetic_field_strength,
                                                            init_state=init_state
                                                        )

            # Save data
            unique_id = f"{args.dataset_id}_paulis{args.simulator_paulis}_field{args.simulator_magnetic_field_strength}_seed{seed}"
            output_dir = Path('data') / unique_id
            output_dir.mkdir(parents=True, exist_ok=True)
            data = {    "trajectories": trajectories,
                        "init_state": init_state,
                        "num_samples": args.dataset_num_samples,
                        "steps": args.simulator_num_steps,
                        "epsilon": args.simulator_epsilon,
                        "paulis": args.simulator_paulis,
                        "magnetic_field_strength": args.simulator_magnetic_field_strength,
                        "seed": seed,
                        "unique_id": unique_id
                    }
            np.save(output_dir / 'data.npy', data)
            print(f'Saved data to: ', output_dir / 'data.npy')

    # Compute mutual information
    if args.eval:
        print('Computing trajectory mutual information')
        # Load data
        if args.dataset_path is not None:
            data_dir = Path(args.dataset_path)
        else:
            # Simulate random data
            unique_id = f"{args.dataset_id}_paulis{args.simulator_paulis}_field{args.simulator_magnetic_field_strength}_seed{args.seeds[0]}"
            data_dir = Path('data') / unique_id

        data = np.load(data_dir / 'data.npy', allow_pickle=True).item()
        trajectories = np.array(data["trajectories"])
        print('Loaded trajectories shape: ', trajectories.shape)

        # Compute mutual information
        measure_mutual_information = compute_mutual_information_from_samples(   trajectories, 
                                                                                paulis=data["paulis"],
                                                                                epsilon=data["epsilon"], 
                                                                                magnetic_field_strength=data["magnetic_field_strength"])

        # Log results
        output_dir = Path('results') / data["unique_id"]
        output_dir.mkdir(parents=True, exist_ok=True)
        data.pop("trajectories") # Remove trajectories from saved data for more efficient storage
        mi_data = data.copy()
        mi_data.update({"mutual_information": measure_mutual_information})
        np.save(output_dir / 'mi_data.npy', mi_data)
        print(f'Saved data to: ', output_dir / 'mi_data.npy')

    # Plot mutual information
    if args.plot_mi_dir is not None:
        epsilons = []
        mi = []
        # Load data
        data_dir = Path(args.plot_mi_dir)
        for subdir in data_dir.iterdir():
            if subdir.is_dir():
                for file in subdir.iterdir():
                    if file.name.endswith("mi_data.npy"):
                        print("Loading mutual information data from: ", file)
                        mi_data = np.load(file, allow_pickle=True).item()
                        epsilons.append(mi_data["epsilon"])
                        mi.append(mi_data["mutual_information"])

        sort_inds = np.argsort(epsilons)
        epsilons = np.array(epsilons)[sort_inds]
        mi = np.array(mi)[sort_inds]
        plt.plot(epsilons, mi, "-o")
        plt.xlabel('Epsilon')
        plt.ylabel('Mutual Information')
        plt.title('Mutual Information between Initial State and Measurement Trajectories')
        plt.savefig(data_dir / 'mutual_information_plot.png')
        print(f'Saved plot to: ', data_dir / 'mutual_information_plot.png')