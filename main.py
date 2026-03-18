import argparse
import sys
import logging
import traceback
from system import System

# Configure logging for better visibility
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def parse_arguments():
    """Parses command-line arguments for the HHCR system."""
    parser = argparse.ArgumentParser(
        description="Cluster-Based Integrated Matheuristic for Health Care (HHCR) System",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Solver settings
    solver_group = parser.add_argument_group("Solver Settings")
    solver_group.add_argument('--nt', type=int, default=8, help="Number of threads for Gurobi solver")
    solver_group.add_argument('--time', type=int, default=300, help="Time limit for solver (seconds)")
    solver_group.add_argument('--out', type=str, default="output", help="Output file name")
    
    # Data sampling settings
    data_group = parser.add_argument_group("Data Settings")
    data_group.add_argument('--n', type=int, default=None, help="Number of requests to subsample (None for all)")
    data_group.add_argument('--seed', type=int, default=None, help="Random seed for subsampling")
    
    # Model hyperparameters
    param_group = parser.add_argument_group("Model Hyperparameters")
    param_group.add_argument('--delta', type=float, default=0.0, help="Penalty for operator downtime")
    param_group.add_argument('--sigma', type=float, default=0.0, help="Penalty for unserved requests")
    param_group.add_argument('--lambda', dest='lambda_val', type=float, default=None, 
                             help="Penalty for unserved time in clustering (lambda)")
    
    # Model selection
    parser.add_argument('--model', type=str, default="greedy", 
                        choices=["greedy", "nominal"], 
                        help="Model selection: 'greedy' maps to CIM (Cluster-based Integrated Matheuristic)")
    
    return parser.parse_args()

def main():
    args = parse_arguments()

    # Construct parameters dictionary for the model
    params = {}
    
    # Penalties are included if either is set to a non-zero value
    if args.delta > 0 or args.sigma > 0:
        params["delta"] = args.delta
        params["sigma"] = args.sigma
        
    # Optional overrides
    if args.n is not None:
        params["n"] = args.n
    if args.seed is not None:
        params["seed"] = args.seed
    if args.lambda_val is not None:
        # The CIM model expects the key "lambda" in the params dictionary
        params["lambda"] = args.lambda_val

    # Map CLI choices to inner System model identifiers
    model_mapping = {
        "greedy": "CIM",
        "nominal": "Nominal"
    }
    
    model_type = model_mapping.get(args.model)
    
    logging.info(f"Initialized {model_type} model")
    logging.info(f"Parameters: {params}")
    
    try:
        # Initialize the system and execute the pipeline
        system = System("HHCR", model_type=model_type, out_file=args.out)
        
        system.fit(
            projects_file="data/patients.csv",
            operators_file="data/operators.csv",
            requests_file="data/requests.csv",
            skills_file="data/skills.csv",
            n_threads=args.nt,
            time_limit=args.time,
            params=params
        )
        
        logging.info("Process completed successfully.")
        
    except KeyboardInterrupt:
        logging.info("Process interrupted by user.")
        sys.exit(0)
    except Exception as e:
        logging.error(f"An error occurred: {e}")
        # Only show traceback for unexpected programmer errors
        if not isinstance(e, (ValueError, FileNotFoundError)):
            traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
