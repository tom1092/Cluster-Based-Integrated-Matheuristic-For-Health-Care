import csv
import copy
import json
import logging
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
from tqdm import tqdm

from preprocessing import PreprocessingModule
from DOM.operator_node import OperatorNode
from DOM.service_node import ServiceNode
from utils import minutes_to_time, append_to_csv


class System:
    """
    Orchestrates the Home Health Care Routing and Scheduling pipeline.
    Responsible for data loading, index/set generation, model setup, and reporting.
    """

    def __init__(self, name: str, model_type: str, out_file: str):
        """
        Initializes the system instance.

        Args:
            name (str): Arbitrary name for the project instance.
            model_type (str): Type of optimization model ('CIM' or 'Nominal').
            out_file (str): Base filename for output CSV results.
        """
        self.name = name
        self.model_type = model_type
        self.out_file = out_file
        self.theta = 0.37  # Default routing scaling parameter

        # Internal collections for DOM objects
        self.projects_objs = []
        self.operators_objs = []
        self.requests_objs = []
        self.skills_objs = []
        self.op_node_objs = []
        self.service_node_objs = []

        # Mathematical sets and parameters
        self.P, self.R, self.D, self.S = [], [], [], []
        self.O, self.O_d, self.K, self.V_obj, self.V = [], [], [], [], []
        self.V_o_d, self.K_o, self.b_o, self.e_o = {}, [], [], []
        self.H_o, self.N_p, self.P_i, self.D_i = [], [], [], []
        self.Q_i, self.K_i, self.T_i, self.alfa_i = [], [], [], []
        self.beta_i, self.C_o, self.G_p = [], [], []
        self.min_oper_required = {}
        self.tau = None
        self.model = None

    def initialize_from_data(self, projects_file: str, operators_file: str,
                             requests_file: str, skills_file: str):
        """
        Populates DOM objects from source CSV datasets.
        """
        preproc = PreprocessingModule(projects_file, operators_file, requests_file, skills_file)
        res = preproc.build_objects()
        (self.projects_objs, self.operators_objs, self.requests_objs,
         self.skills_objs, self.op_node_objs, self.service_node_objs) = res

    def _compute_most_bounds(self, R_indices, D_indices, Q_indices, T_indices, alfa_indices, beta_indices):
        """
        Heuristically computes minimum operator requirements using discretized time intervals.
        (Internal utility for create_sets).
        """
        min_oper_required = {}
        # Planning horizon definitions
        horizon_days = range(7)
        morning_slots = range(7*60, 11*60, 10)
        afternoon_slots = range(18*60, 21*60 + 30, 10)

        for d in horizon_days:
            # Morning Session: Max simultaneous demand for requests ending before 12:30
            req_morning = [i for i in R_indices if D_indices[i] == d and beta_indices[i] <= 12*60]
            max_m = 0
            for t in morning_slots:
                count = sum(Q_indices[i] for i in req_morning if T_indices[i] >= beta_indices[i] - alfa_indices[i] 
                            and beta_indices[i] <= t < alfa_indices[i] + T_indices[i])
                max_m = max(max_m, count)
            min_oper_required[d, 0] = max_m

            # Afternoon Session: Max demand for requests starting after 16:00
            req_afternoon = [i for i in R_indices if D_indices[i] == d and alfa_indices[i] >= 16*60]
            max_a = 0
            for t in afternoon_slots:
                count = sum(Q_indices[i] for i in req_afternoon if T_indices[i] >= beta_indices[i] - alfa_indices[i]
                            and beta_indices[i] <= t < alfa_indices[i] + T_indices[i])
                max_a = max(max_a, count)
            min_oper_required[d, 1] = max_a
            
        return min_oper_required

    def create_sets(self):
        """
        Analyzes DOM objects to generate structured indices and constraints for model injection.
        """
        # Global ranges
        P = list(range(len(self.projects_objs)))
        R = list(range(len(self.requests_objs)))
        D = list(range(7))
        S = [0, 1]
        O = list(range(len(self.operators_objs)))
        K = list(range(len(self.skills_objs)))

        # Availability and Skills
        O_d = [[o for o in O if d in self.operators_objs[o].available_days] for d in D]
        K_o = [[s for s in K if self.skills_objs[s].id in self.operators_objs[o].skills] for o in O]

        # Node network mapping
        V_obj = self.service_node_objs + self.op_node_objs
        V = list(range(len(V_obj)))

        # Operator-Day feasibility mapping
        V_o_d = {}
        for idx in V:
            if isinstance(V_obj[idx], ServiceNode):
                day, skills_ids = V_obj[idx].request.day, V_obj[idx].request.skills
                # Convert request skill IDs to indices to match K_o
                r_skills = [s for s in K if self.skills_objs[s].id in skills_ids]
                for o in O_d[day]:
                    if set(r_skills) <= set(K_o[o]):
                        V_o_d.setdefault((o, day), []).append(idx)

        # Map start/end depots per operator
        b_o, e_o = [], []
        for o_idx in O:
            op_id = self.operators_objs[o_idx].id
            b_o.append(next(i for i, n in enumerate(V_obj) if isinstance(n, OperatorNode) and n.operator.id == op_id and n.type == "ob"))
            e_o.append(next(i for i, n in enumerate(V_obj) if isinstance(n, OperatorNode) and n.operator.id == op_id and n.type == "oe"))

        # Flatten request attributes into lists for efficient lookup
        H_o = [op.max_weekly_hours for op in self.operators_objs]
        N_p = [len([r for r in self.requests_objs if r.project.id == p_objs.id]) for p_objs in self.projects_objs]
        P_i = [next(p_idx for p_idx, p_obj in enumerate(self.projects_objs) if req.project.id == p_obj.id) for req in self.requests_objs]
        D_i = [req.day for req in self.requests_objs]
        Q_i = [req.n_operators_required for req in self.requests_objs]
        K_i = [[s for s in K if self.skills_objs[s].id in req.skills] for req in self.requests_objs]
        T_i = [req.duration for req in self.requests_objs]
        alfa_i = [req.min_time_begin for req in self.requests_objs]
        beta_i = [req.max_time_begin for req in self.requests_objs]
        C_o = [1.5 * op.hourly_rate for op in self.operators_objs]
        G_p = [p.weekly_revenue for p in self.projects_objs]

        # Bounds calculation
        min_oper_required = self._compute_most_bounds(R, D_i, Q_i, T_i, alfa_i, beta_i)

        # Load routing overheads (Travel times)
        import ast
        try:
            with open("distance_matrix.json", "r") as f:
                self.tau = ast.literal_eval(f.read())
        except (FileNotFoundError, ValueError, SyntaxError):
            # Fallback to empty travel times if file missing/invalid
            print("Warning: Routing matrix not found or invalid format. Defaulting to empty.")
            self.tau = {}

        return (P, R, D, S, O, O_d, K, V_obj, V, V_o_d, K_o, b_o, e_o, H_o, N_p,
                P_i, D_i, Q_i, K_i, T_i, alfa_i, beta_i, C_o, G_p, min_oper_required)

    def fit(self, projects_file: str, operators_file: str, requests_file: str,
            skills_file: str, n_threads: int, time_limit: int, params: dict = {}):
        """
        Executes the optimization pipeline using the specified model type.
        """
        self.initialize_from_data(projects_file, operators_file, requests_file, skills_file)
        
        # Unpack sets into instance variables
        (self.P, self.R, self.D, self.S, self.O, self.O_d, self.K, self.V_obj, self.V,
         self.V_o_d, self.K_o, self.b_o, self.e_o, self.H_o, self.N_p, self.P_i,
         self.D_i, self.Q_i, self.K_i, self.T_i, self.alfa_i, self.beta_i, self.C_o,
         self.G_p, self.min_oper_required) = self.create_sets()

        if self.model_type == "Nominal":
            from models.nominal_model import Nominal
            self.model = Nominal(
                self.P, self.R, self.D, self.S, self.O, self.O_d, self.K, self.V_obj,
                self.V, self.V_o_d, self.K_o, self.b_o, self.e_o, self.H_o, self.N_p,
                self.P_i, self.D_i, self.Q_i, self.K_i, self.T_i, self.alfa_i,
                self.beta_i, self.C_o, self.G_p, self.tau, self.theta,
                self.min_oper_required, params=params
            )
        elif self.model_type == "CIM":
            from models.cim import CIM
            # Load project coordinates if using CIM
            coords_file = "data/coords.csv"
            try:
                coords_df = pd.read_csv(coords_file)
                coords_dict = {i: (coords_df.iloc[i, 1], coords_df.iloc[i, 2]) for i in range(len(coords_df))}
            except Exception as e:
                print(f"Warning: Failed to load {coords_file}. Error: {e}")
                coords_dict = {}

            self.model = CIM(
                self.P, self.R, self.D, self.S, self.O, self.O_d, self.K, self.V_obj,
                self.V, self.V_o_d, self.K_o, self.b_o, self.e_o, self.H_o, self.N_p,
                self.P_i, self.D_i, self.Q_i, self.K_i, self.T_i, self.alfa_i,
                self.beta_i, self.C_o, self.G_p, self.tau, self.theta,
                self.min_oper_required, coords_dict, params=params
            )
        elif self.model_type == "NominalBenderV1":
            from models.nominal_model_bender_v1 import NominalModelBenderV1
            self.model = NominalModelBenderV1(
                self.P, self.R, self.D, self.S, self.O, self.O_d, self.K, self.V_obj,
                self.V, self.V_o_d, self.K_o, self.b_o, self.e_o, self.H_o, self.N_p,
                self.P_i, self.D_i, self.Q_i, self.K_i, self.T_i, self.alfa_i,
                self.beta_i, self.C_o, self.G_p, self.tau, self.theta,
                self.min_oper_required, params=params
            )

        elif self.model_type == "NominalDayDecomposition":
            from models.nominal_model_day_decomposition import NominalModelDayDecomposition

            self.model = NominalModelDayDecomposition(
                self.P, self.R, self.D, self.S, self.O, self.O_d, self.K, self.V_obj,
                self.V, self.V_o_d, self.K_o, self.b_o, self.e_o, self.H_o, self.N_p,
                self.P_i, self.D_i, self.Q_i, self.K_i, self.T_i, self.alfa_i,
                self.beta_i, self.C_o, self.G_p, self.tau, self.theta,
                self.min_oper_required, params=params
            )
        
        if self.model:
            self.model.optimize(n_threads, time_limit)

    def print_results(self, x, y, z, u, w, w_hat, obj, ub, gap):
        """
        Reports optimization results to console and output CSV.
        """
        with open(self.out_file, 'w', newline='') as f:
            writer = csv.writer(f, delimiter='|')
            writer.writerow(["request", "project", "day", "assigned_operator", "start_time", "duration"])

            eps = 1e-4
            for (i, o) in u.keys():
                if np.abs(u[i, o] - 1) < eps:
                    request = self.requests_objs[i]
                    h, m = minutes_to_time(w[i, o])
                    print(f"Req {i} (Proj {request.project.id}) on Day {request.day} -> Op {o} @ {h:02d}:{m:02d} ({request.duration} min)")
                    writer.writerow([i, request.project.id, request.day, o, f"{h:02d}:{m:02d}", request.duration])

        self.get_results_stats(x, y, z, u, w, w_hat, obj, ub, gap)
    
    def get_results_stats(self, x, y, z, u, w, w_hat, obj, ub, gap):
        """
        Computes KPIs and appends a summary row to the stats CSV.
        """
        eps = 1e-4
        served_reqs = [i for (i, o) in u.keys() if np.abs(u[i, o] - 1) < eps]
        used_ops = set(o for (i, o) in u.keys() if np.abs(u[i, o] - 1) < eps)
        accepted_projs = [i for i in z.keys() if np.abs(z[i] - 1) < eps]

        apr = (len(accepted_projs) / len(self.projects_objs) * 100) if self.projects_objs else 0
        uor = (len(used_ops) / len(self.operators_objs) * 100) if self.operators_objs else 0
        srr = (len(served_reqs) / len(self.requests_objs) * 100) if self.requests_objs else 0

        total_duration = sum(r.duration for r in self.requests_objs)
        served_duration = sum(self.requests_objs[i].duration for i in served_reqs)
        str_pct = (served_duration / total_duration * 100) if total_duration > 0 else 0

        print(f"\n--- Statistics Summary ---")
        print(f"Project Acceptance: {apr:.1f}% | Operator Utilization: {uor:.1f}%")
        print(f"Request Coverage:   {srr:.1f}% | Workload Coverage: {str_pct:.1f}%")
        print(f"Objective Value:    {obj:.2f} | Optimality Gap: {gap:.2f}%")

        # Routing cost aggregation
        morning_reqs = [i for i in self.R if self.requests_objs[i].max_time_begin <= 12 * 60]
        afternoon_reqs = [i for i in self.R if self.requests_objs[i].min_time_begin >= 16 * 60]
        
        tr_cost = self.theta * sum(
            self.tau.get((self.requests_objs[i].project.id, self.requests_objs[j].project.id), 0) * x[i, j, o, d]
            for (o, d) in self.V_o_d.keys()
            for i in self.V_o_d[o, d]
            for j in self.V_o_d[o, d] if i != j
            if (i in morning_reqs and j in morning_reqs) or (i in afternoon_reqs and j in afternoon_reqs)
        )
        print(f"Estimated Travel Cost: {tr_cost:.2f}")

        # Summary line for long-term tracking
        summary = [len(self.projects_objs), len(self.operators_objs), len(self.requests_objs),
                    apr, uor, srr, str_pct, 0, 0, tr_cost, obj, ub, gap]
        append_to_csv(self.out_file.replace(".csv", "_stats.csv"), summary)
