import gurobipy as gp
from gurobipy import GRB, quicksum
import numpy as np


class DAKMedoids:
    """
    Distribution Aware K-Medoids (DAK-Medoids) clustering model.
    
    This Mixed-Integer Programming (MIP) model partitions a set of health care requests
    into K clusters. Unlike standard K-Medoids, it incorporates 'distribution awareness' 
    by considering:
    1.  Geographic proximity (travel times).
    2.  Workload balancing (service durations).
    3.  Resource constraints (operator availability over time slots).
    
    The goal is to group requests such that each group can be efficiently served by a 
    subset of operators, minimizing both travel overhead and the penalty for unserved 
    requests.
    """

    def __init__(self, R, P, K, tau, w, m_matrix, max_op, rho, sigma, P_i, T_i, Q_i, lambda_=1):
        """
        Initializes the DAK-Medoids clustering model with problem data.

        Args:
            R (list): Indices of requests to be clustered.
            P (list): Indices of projects/patients (geographic locations).
            K (int): Target number of clusters (medoids).
            tau (dict): Travel time matrix between project IDs (tuple keys: (id1, id2)).
            w (dict): Weights for each point (deprecated or reserved for future use).
            m_matrix (dict): Matrix of operator demand per request and time slot.
            max_op (int): Total number of operators available for this session.
            rho (float): Scaling factor for travel costs.
            sigma (float): Penalty weight for unserved requests.
            P_i (list): Mapping from request index to project ID.
            T_i (list): Mapping from request index to service duration.
            Q_i (list): Mapping from request index to number of operators required.
            lambda_ (float): Objective trade-off: higher values prioritize serving more requests.
        """
        self.R = R
        self.P = P
        self.K = K
        self.tau = tau
        self.w = w
        self.m_matrix = m_matrix
        self.max_op = max_op
        self.rho = rho
        self.sigma = sigma
        self.T_i = T_i
        self.Q_i = Q_i
        self.P_i = P_i
        self.lambda_ = lambda_
        
        # Calculate total service time across all requests for proportional balancing
        self.total_time = sum(self.T_i[r] for r in self.R) if self.R else 0
        
        # Pre-group requests by project for fast lookup
        self.R_p = {p: [r for r in self.R if self.P_i[r] == p] for p in self.P}

        # Initialize Gurobi model silently
        env = gp.Env(empty=True)
        env.setParam('OutputFlag', 0)
        env.start()
        self.model = gp.Model("DAK-Medoids", env=env)
        self.y = None  # Medoid selection indicators
        self.m = None  # Integer number of operators assigned to each medoid
        self.z = None  # Assignment indicators: request i assigned to medoid j

    def solve(self, time_limit=150, n_threads=8):
        """
        Builds and solves the DAK-Medoids optimization problem.

        The model optimizes medoid selection and request assignment to minimize 
        travel distances and maximize service coverage while ensuring that the 
        operator capacity for each cluster is not exceeded in any time slot.

        Args:
            time_limit (int): Solver timeout in seconds.
            n_threads (int): Maximum threads for parallel optimization.

        Returns:
            bool: True if a feasible solution was found before the timeout.
        """
        if not self.R:
            return False

        # 1. Identify active time slots from the demand matrix
        # m_matrix expected keys: (request_index, slot_index)
        slots = sorted(list(set(k[1] for k in self.m_matrix.keys())))

        # 2. Decision Variables
        # y[j] = 1 if request j is selected as a medoid
        self.y = self.model.addVars(self.R, vtype=GRB.BINARY, name="y")
        # m[j] = number of operators allocated to cluster j
        self.m = self.model.addVars(self.R, vtype=GRB.INTEGER, lb=0, name="m")
        # z[i, j] = 1 if request i is assigned to cluster with medoid j
        self.z = self.model.addVars(self.R, self.R, vtype=GRB.BINARY, name="z")

        # 3. Structural Constraints
        # Exactly K medoids must be chosen
        self.model.addConstr(quicksum(self.y[j] for j in self.R) == self.K, name="k_medoids")

        # Operators can only be assigned to active medoids
        for j in self.R:
            self.model.addConstr(self.m[j] <= self.y[j] * self.max_op, name=f"op_link_{j}")

        # Allocation: each request assigned to at most one cluster
        for i in self.R:
            self.model.addConstr(quicksum(self.z[i, j] for j in self.R) <= 1, name=f"assign_{i}")
            # Request can only be assigned to an active medoid
            for j in self.R:
                self.model.addConstr(self.z[i, j] <= self.y[j], name=f"link_{i}_{j}")

        # 4. Capacity & Proportional Constraints
        # For each cluster j and time slot t, the number of allocated operators m[j] 
        # must satisfy the simultaneous demand of assigned requests.
        for j in self.R:
            for t in slots:
                self.model.addConstr(
                    self.m[j] >= quicksum(self.m_matrix.get((i, t), 0) * self.z[i, j] for i in self.R),
                    name=f"cap_{j}_{t}"
                )

            # Fairness/Balancing: operators allocated should be proportional to the cluster's workload
            if self.total_time > 0:
                workload_j = quicksum(self.T_i[i] * self.z[i, j] for i in self.R)
                self.model.addConstr(self.m[j] >= (self.max_op / self.total_time) * workload_j - 1, name=f"bal_low_{j}")
                self.model.addConstr(self.m[j] <= (self.max_op / self.total_time) * workload_j + 1, name=f"bal_high_{j}")

        # Total allocated operators must match available pool exactly
        self.model.addConstr(quicksum(self.m[j] for j in self.R) == self.max_op, name="total_ops")

        # 5. Objective Function
        # Component A: Minimize round-trip travel approximation (i -> medoid -> i)
        dist_cost = quicksum(
            (self.tau.get((self.P_i[i], self.P_i[j]), 0) + self.tau.get((self.P_i[j], self.P_i[i]), 0)) * self.z[i, j]
            for i in self.R for j in self.R
        )
        
        # Component B: Minimize weighted unserved time (requests not assigned to any cluster)
        unserved_cost = quicksum(
            self.T_i[i] * self.Q_i[i] * (1 - quicksum(self.z[i, j] for j in self.R))
            for i in self.R
        )

        self.model.setObjective(self.rho * dist_cost + self.lambda_ * unserved_cost, GRB.MINIMIZE)

        # 6. Solver Execution
        self.model.setParam('TimeLimit', time_limit)
        self.model.setParam('Threads', n_threads)
        self.model.setParam('OutputFlag', 0)
        self.model.optimize()

        return self.model.SolCount > 0

    def get_clusters(self):
        """
        Extracts indices of requests grouped into each cluster.
        
        Returns:
            dict: {cluster_index: [list_of_request_indices]}
        """
        clusters = {}
        if self.model.SolCount > 0:
            active_medoids = [j for j in self.R if self.y[j].X > 0.5]
            for idx, m_idx in enumerate(active_medoids):
                clusters[idx] = [i for i in self.R if self.z[i, m_idx].X > 0.5]
        return clusters

    def get_num_operators(self):
        """
        Retrieves the optimized operator allocation for each active cluster.
        
        Returns:
            list: Integer counts of operators assigned to each cluster.
        """
        if self.model.SolCount > 0:
            return [int(np.round(self.m[j].X, 0)) for j in self.R if self.y[j].X > 0.5]
        return []

    def get_unserved_requests(self):
        """
        Identifies requests that were not assigned to any cluster (due to constraints or cost).
        
        Returns:
            list: Indices of unserved requests.
        """
        if self.model.SolCount > 0:
            return [i for i in self.R if all(self.z[i, j].X < 0.5 for j in self.R)]
        return list(self.R)
