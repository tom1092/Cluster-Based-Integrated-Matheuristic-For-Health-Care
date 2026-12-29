# A Cluster-based Integrated Matheuristic For Health Care

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Gurobi](https://img.shields.io/badge/Gurobi-9.0%2B-green.svg)](https://www.gurobi.com/)

This repository provides the reference implementation for the research paper:
**"Integrated Decisions in Home Care Planning: An Exact Formulation and a Cluster-Based Matheuristic"**

## Abstract

This work addresses a comprehensive Home Health Care Planning Problem that integrates multiple interdependent decisions, including rostering, assignment, synchronization, and routing. The proposed mathematical formulation incorporates session-dependent constraints and double-shift logic, effectively capturing the operational complexity of modern home care systems. To overcome the computational intractability of large-scale instances, a clustering-based matheuristic was developed to decompose the problem while preserving overall solution quality.

The model and heuristic were evaluated on a real-world instance featuring 1,400 service requests from 249 patients over a one-week horizon. Results demonstrate that the proposed method consistently delivers high-quality solutions within practical computational timeframes, enabling providers to effectively balance competing operational priorities across various stakeholders.

## Project Overview

This project implements both a full Mixed-Integer Programming (MIP) formulation and a Cluster-based Integrated Matheuristic (CIM) designed for the Home Health Care Routing and Scheduling Problem (HHCRS). The implementation provides an exact mathematical model for benchmark optimality, while the matheuristic enables solving large-scale challenges through a decomposition strategy that combines geographic clustering with session-based optimization.

## Dependencies

The project requires Python 3.8+ and the following libraries:

- **gurobipy**: Gurobi Optimizer interface for solving Mixed-Integer Programming models.
- **numpy**: Numerical computing and array operations.
- **pandas**: Data manipulation and CSV processing.
- **matplotlib**: Generation of statistical plots and dashboards.
- **tqdm**: Progress tracking for session-based optimization.

## Installation

Ensure that a valid Gurobi license is installed on the system. You can install the required Python packages via pip:

```bash
pip install gurobipy numpy pandas matplotlib tqdm
```

## Directory Structure

- `main.py`: Entry point for the solver, handling CLI arguments and execution flow.
- `system.py`: High-level system orchestrator that manages the pipeline from preprocessing to report generation.
- `preprocessing.py`: Module for loading and validating input data from CSV files.
- `utils.py`: Collection of utility functions for time conversion and data visualization.
- `models/`:
  - `cim.py`: The Cluster-based Integrated Matheuristic logic.
  - `dak_medoids.py`: The DAK-Medoids clustering MIP formulation.
  - `nominal_model.py`: Standard Mixed-Integer Programming model for the HHCRS.
  - `nominal_model_bender_v1.py`: The Logic Based Benders Decomposiion approach described in the revisions of the paper.
  - `nominal_model_day_decomposition.py`: The heuristic day decomposition approach of the problem described in the revision of the paper
- `DOM/`: Domain Object Model containing class definitions for Requests, Projects, and Operators.
- `results/`: Folder containing the results of each run of the CIM method.
- `schedules/`: Folder containing the obtained schedules for each operator during the week using the CIM method.

## Input Data Configuration

The system expects input data in CSV format within a `data/` directory. Required files include:

- `patients.csv`: Geographic and demographic information for patients.
- `operators.csv`: Skills, availability, and hourly rates of health care providers.
- `requests.csv`: Service requirements, inklusive time windows (HH.MM format) and durations.
- `skills.csv`: Definition of technical skills required for operations.
- `coords.csv`: Latitude and longitude for clustering based on spatial distance.

**Note on Privacy**: For privacy and confidentiality reasons, the datasets currently included in this repository are synthetic/fictitious and are intended for testing and demonstration purposes only. They do not represent the actual sensitive data utilized for the evaluation presented in the paper.

## Usage

The solver can be executed via the command line. Below is an example command for a standard run:

```bash
python main.py --model greedy --lambda 50.0 --delta 0.1 --sigma 0.2 --nt 4 --time 100
```

### Command Line Arguments

- `--model`: Algorithm selection. `greedy` utilizes the CIM matheuristic, while `nominal` runs the full MIP formulation.
- `--lambda`: Balancing parameter for the clustering phase (Trade-off between distance and unserved penalties).
- `--delta`: Weight for operator downtime penalty in the objective function.
- `--sigma`: Weight for unserved request penalty in the objective function.
- `--n`: (Optional) Number of requests to subsample for testing.
- `--seed`: (Optional) Random seed for reproducible subsampling.
- `--nt`: Number of threads assigned to the Gurobi solver.
- `--time`: Time limit (seconds) for each individual cluster refinement.

## Algorithmic Methodology (CIM)

The CIM model processes each session through three distinct steps:

1. **Phase 1 (DAK-Medoids)**: Groups requests into K clusters based on geographic proximity and operator capacity limits.
2. **Phase 2 (OMCS)**: A "One-step Minimum Cost Selection" greedy heuristic creates a warm-start feasible solution.
3. **Phase 3 (MIP-HHCRS)**: A Mixed-Integer Program refines each cluster's schedule and route to obtain the optimal solution for that cluster.

## Outputs

At the conclusion of the execution, the project generates:

1. **Detailed Schedule**: A CSV file (e.g., `schedules/sched_...csv`) mapping each request to its assigned operator, including the scheduled start time and duration.
2. **Operator Statistics**: A CSV file (e.g., `results/result_stats_...csv`) containing aggregate performance metrics such as working time, routing time, and overall costs.
3. **Statistical Plot**: A PNG image (e.g., `results/result_stats_...png`) providing a visual representation of workload distribution across all operators.
