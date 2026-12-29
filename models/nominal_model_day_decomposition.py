
import numpy as np
import gurobipy as gp
from gurobipy import *
import csv
from DOM.service_node import ServiceNode
import time

class NominalModelDayDecomposition:

    #Constructor
    def __init__(self, P:list, R:list, D:list, S:list, O:list, O_d:list, K:list, V_obj: list, V:list, V_o_d: dict, K_o:list, b_o:list, e_o:list, H_o:list, N_p:list, 
                 P_i:list, D_i:list, Q_i:list, K_i:list, T_i:list, alfa_i:list, beta_i:list, C_o:list, G_p:list, tau: dict, rho: float, 
                 min_oper_required: dict, params: dict = None):
        

        # Set MemLimit when creating the environment
        self.env = gp.Env(empty=True)
        self.env.setParam('MemLimit', 16)  # Set memory limit to 16 GB
        self.env.start()

        self.env.setParam('OutputFlag', 1)  # enable output
        
        self.sub_models = [gp.Model("Sub Model: " + str(i), env=self.env) for i in range(len(D))]
        self.P = P
        self.R = R
        self.D = D
        self.S = S
        self.O = O
        self.O_d = O_d
        self.K = K
        self.V_obj = V_obj
        self.V = V
        self.V_o_d = V_o_d
        self.K_o = K_o
        self.b_o = b_o
        self.e_o = e_o
        self.H_o = H_o
        self.N_p = N_p
        self.P_i = P_i
        self.D_i = D_i
        self.Q_i = Q_i
        self.K_i = K_i
        self.T_i = T_i
        self.alfa_i = alfa_i
        self.beta_i = beta_i
        self.C_o = C_o
        self.G_p = G_p

        # Default penalties
        self.delta = 0      # Penalty for downtime of operators
        self.sigma = 0.2    # Penalty for unserved requests
        self.n_sample = len(self.R)
        self.seed = 0

        if params:
            self.delta = params.get("delta", self.delta)
            self.sigma = params.get("sigma", self.sigma)
            self.n_sample = params.get("n", self.n_sample)
            self.seed = params.get("seed", self.seed)
        
        # Travel parameters
        self.rho = rho  # Reimbourment rate
        self.tau = tau    # Travel times
        self.max_ov_session = 60
        self.max_ov_week = 300

         # Define requests by session
        self.morning_requests = [i for i in self.R if self.V_obj[i].request.max_time_begin <= 12 * 60]
        self.afternoon_requests = [i for i in self.R if self.V_obj[i].request.min_time_begin >= 16 * 60]

        self.S_i = {i: 0 if i in self.morning_requests else 1 for i in self.R}

        self.n_opt_cuts = 0
        self.n_feas_cuts = 0

    def subsample_data(self, n_sample: int = 45, seed: int = 0):
        """
        Subsamples the current dataset to reduce the problem size for testing.

        Args:
            n_sample (int): Target number of requests to include.
            seed (int): Seed for random selection reproducibility.
        """
        np.random.seed(seed)
        
        # Heuristic: assume each operator can handle at most 20 requests
        n_op = int(np.ceil(n_sample / 20))

        self.R = np.random.choice(self.R, size=min(n_sample, len(self.R)), replace=False).tolist()
        self.morning_requests = [i for i in self.morning_requests if i in self.R]
        self.afternoon_requests = [i for i in self.afternoon_requests if i in self.R]

        # Filter operators
        self.O = np.random.choice(self.O, size=min(n_op, len(self.O)), replace=False).tolist()
        for d in self.D:
            self.O_d[d] = [o for o in self.O_d[d] if o in self.O]

        # Update reachable nodes per operator/day
        self.V_o_d = {(o, d): [i for i in nodes if i in self.R] 
                        for (o, d), nodes in self.V_o_d.items() 
                        if o in self.O_d[d]}

       

    

    def MOST(self, R: list, init_time: float, end_time: float, gamma: float = 5):
        """
        Calculates a lower bound on the number of operators required to serve requests simultaneously.

        Args:
            R (list): Set of requests to evaluate.
            init_time (float): Start time of the session in minutes.
            end_time (float): End time of the session in minutes.

        Returns:
            tuple: (max_operators, demand_matrix)
        """
        session_duration = end_time - init_time
        n_slots = int(session_duration // gamma)
        T = {}

        for i in R:
            for slot in range(n_slots):
                instant = init_time + (slot * gamma)
                # Deterministic check: is the request active at this specific instant?
                if self.beta_i[i] <= instant < (self.alfa_i[i] + self.T_i[i]):
                    T[i, slot] = self.Q_i[i]
                else:
                    T[i, slot] = 0

        # Calculate demand per slot
        demand_per_slot = []
        for t in range(n_slots):
            demand_per_slot.append(sum(T[i, t] for i in R))

        max_demand = max(demand_per_slot) if demand_per_slot else 0
        return int(np.ceil(max_demand)), T




    def initialize_sub(self, n_threads:int, time_limit:int, day:int):


        """
        This method optimizes a subproblem for a specific day considering the unserved, routing and scheduling cost
        """


        self.sub_models[day] = gp.Model("Sub Model " + str(day), env=self.env)



        #----DECISION VARIABLES-----

        M = 21*60 + 30
        R_d = [i for i in self.R if self.D_i[i] == day]
       
        morning_requests_of_day = [i for i in R_d if self.S_i[i] == 0]
        afternoon_requests_of_day = [i for i in R_d if self.S_i[i] == 1]


        z = self.sub_models[day].addVars(R_d, vtype=GRB.BINARY, name="z")

        # for i in range(len(self.P)):
        #     z[i].lb = 1

        #x_i_j_o is a binary variable that is 1 if operator o (available on day d) travels on arc i-j on day d
        x = {}
        for o in self.O_d[day]:
            for i in R_d:
                for j in R_d:
                    #Here we consider only the arcs between requests in the same session
                    if i != j and ((i in self.morning_requests and j in self.morning_requests) or (i in self.afternoon_requests and j in self.afternoon_requests)):
                        x[i, j, o] = self.sub_models[day].addVar(vtype=GRB.BINARY, name="x_"+str(i)+"_"+str(j)+"_"+str(o))
            
            b_o = self.b_o[o]
            e_o = self.e_o[o]
            for i in R_d:
                x[b_o, i, o] = self.sub_models[day].addVar(vtype=GRB.BINARY, name="x_"+str(b_o)+"_"+str(i)+"_"+str(o))
            
            for i in R_d:
                x[i, e_o, o] = self.sub_models[day].addVar(vtype=GRB.BINARY, name="x_"+str(i)+"_"+str(e_o)+"_"+str(o))


        #u_i_o is a binary variable that is 1 if operator o (which is available on the day of request i and it has the relative skills) serves request i
        u = {}
        for i in R_d:
            for o in self.O_d[day]:
                if set(self.K_i[i]) <= set(self.K_o[o]):
                    u[i, o] = self.sub_models[day].addVar(vtype=GRB.BINARY, name="u_"+str(i)+"_"+str(o)) # type: ignore


        #y_o_d_s is a binary variable that is 1 if operator o (available on day d) works on day d in session s if there are request available on day d for operator o
        y = {}
        for o in self.O_d[day]:
            #if there are requests on day d with skills compatible with operator o
            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in R_d):
                for s in self.S:    
                    y[o, s] = self.sub_models[day].addVar(vtype=GRB.BINARY, name="y_"+str(o)+"_"+str(s))


        #y_hat[o] = 1 if operator o works both sessions on day d (double shift)
        y_hat = {}
        for o in self.O_d[day]:
            #if there are requests on day d with skills compatible with operator o
            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in R_d):
                y_hat[o] = self.sub_models[day].addVar(vtype=GRB.BINARY, name="y_hat_"+str(o))
        


        #w_i_o is the starting time of the service of request i by operator o (if the day of request i is available for operator o and the relative skills are compatible)
        w = {}
        for i in R_d:
            for o in self.O_d[day]:
                if set(self.K_i[i]) <= set(self.K_o[o]):
                    w[i, o] = self.sub_models[day].addVar(vtype=GRB.CONTINUOUS, lb = 0, ub = M, name="w_"+str(i)+"_"+str(o)) # type: ignore



        #\hat{w}_i_o_d_s is the time of day d in sessions s when operator o (available on day d) begin/ends (i=0, i=1) the working shift
        w_hat = {}
        for o in self.O_d[day]:
            #if there are requests on day d with skills compatible with operator o
            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in R_d):
                b_o = self.b_o[o]
                e_o = self.e_o[o]
                for i in [b_o, e_o]:
                    for s in self.S:
                        w_hat[i, o, s] = self.sub_models[day].addVar(vtype=GRB.CONTINUOUS, lb = 0, ub = M, name="w_hat_"+str(i)+"_"+str(o)+"_"+str(s))


        #Idle time
        d_io = {}
        for i in R_d:
            compatible_operators = [o for o in self.O_d[day] if set(self.K_i[i]) <= set(self.K_o[o])]
            for o in compatible_operators:
                d_io[i, o] = self.sub_models[day].addVar(vtype=GRB.CONTINUOUS, lb = 0, name="d_"+str(i)+"_"+str(o))            


        #Variables to store the partial objective function value
        routing_cost = {}
        idle_cost = {}
        unserved_cost = {}
        for s in self.S:
            routing_cost[s] = self.sub_models[day].addVar(vtype=GRB.CONTINUOUS, name=f"routing_cost_{s}", lb = 0)
            idle_cost[s] = self.sub_models[day].addVar(vtype=GRB.CONTINUOUS, name=f"idle_cost_{s}", lb = 0)
            unserved_cost[s] = self.sub_models[day].addVar(vtype=GRB.CONTINUOUS, name=f"unserved_cost_{s}", lb = 0)
        

                
        #----CONSTRAINTS-----
        
        
        #Constraint (5)
        for o in self.O_d[day]:
            #Create the constraints only if the day is the one we are considering in the subproblem
            b_o = self.b_o[o]
            self.sub_models[day].addConstr(gp.quicksum(x[b_o, j, o] for j in R_d) == gp.quicksum(y[o, s] for s in self.S), name = f"constraint_2_{o}_{day}")



        # Constraint (6)
        # Flow conservation
        for o in self.O_d[day]:
            #Create the constraints only if the day is the one we are considering in the subproblem
            b_o = self.b_o[o]
            e_o = self.e_o[o]
            for j in R_d:      
                r_not_j = [i for i in R_d if self.S_i[i] == self.S_i[j] and i != j]
                self.sub_models[day].addConstr(gp.quicksum(x[i, j, o] for i in r_not_j + [b_o]) == gp.quicksum(x[j, i, o] for i in r_not_j + [e_o]), name = f"constraint_3m_{j}_{o}")
        

        #Constraint (7)
        for o in self.O_d[day]:
            e_o = self.e_o[o]
            compatible_requests = [i for i in R_d if set(self.K_i[i]) <= set(self.K_o[o])]
            self.sub_models[day].addConstr(gp.quicksum(x[i, e_o, o] for i in compatible_requests) == gp.quicksum(y[o, s] for s in self.S), name = f"constraint_4_{o}_{day}")



        #Constraint (8)
        #If an operator serves a request i, then he must travel at least an arc from i to another request j or to the end-node
        for o in self.O_d[day]:
            compatible_requests_morning = [i for i in R_d if set(self.K_i[i]) <= set(self.K_o[o]) and self.S_i[i] == 0]
            for i in compatible_requests_morning:
                self.sub_models[day].addConstr(gp.quicksum(x[i, j, o] for j in compatible_requests_morning + [self.e_o[o]] if j != i) == u[i, o], name = f"constraint_8_{i}_{o}_{day}")
            compatible_requests_afternoon = [i for i in R_d if set(self.K_i[i]) <= set(self.K_o[o]) and self.S_i[i] == 1]
            for i in compatible_requests_afternoon:
                self.sub_models[day].addConstr(gp.quicksum(x[i, j, o] for j in compatible_requests_afternoon + [self.e_o[o]] if j != i) == u[i, o], name = f"constraint_8_{i}_{o}_{day}")

        
        # Constraint 9 Link z and u
        for i in R_d:
            day_index = self.D_i[i]
            if day_index == day:
                compatible_operators = [o for o in self.O_d[day_index] if set(self.K_i[i]) <= set(self.K_o[o])]
                self.sub_models[day].addConstr(gp.quicksum(u[i, o] for o in compatible_operators) == z[i] * self.Q_i[i], name = f"constraint_link_z_y_{i}")



        

        # Constraints (10 - 11) Double shift logic 
        for o in self.O_d[day]:
            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.R if self.D_i[i] == day):
                for s in self.S:
                    self.sub_models[day].addConstr(y_hat[o] <= y[o, s], name=f"double_shift_link1_{o}_{day}_{s}")
                self.sub_models[day].addConstr(y_hat[o] >= y[o, 0] + y[o, 1] - 1, name=f"double_shift_link2_{o}_{day}")


        #Constraint (12)
        #If operator works on day d then he must begin his morning shift not before the seven
        for o in self.O_d[day]:
            #if there are requests on day d with skills compatible with operator o in the morning
            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.morning_requests if self.D_i[i] == day):
                b_o = self.b_o[o]
                self.sub_models[day].addConstr(w_hat[b_o, o, 0] >= 7*60*y[o, 0], name = f"constraint_8_{o}_{day}")

        
            
        #Constraint (13)
        for o in self.O_d[day]:
            #if there are requests on day d with skills compatible with operator o in the morning
            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.morning_requests if self.D_i[i] == day):
                e_o =  self.e_o[o]
                self.sub_models[day].addConstr(w_hat[e_o, o, 0] <= (12*60 + 30)*y[o, 0] - 60*y_hat[o], name = f"constraint_9_{o}_{day}")



        #Constraint (14) 
        for o in self.O_d[day]:
            #if there are requests on day d with skills compatible with operator o in the afternoon
            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.afternoon_requests if self.D_i[i] == day):
                b_o = self.b_o[o]
                self.sub_models[day].addConstr(w_hat[b_o, o, 1] >= 16*60*y[o, 1] + 2*60*y_hat[o], name = f"constraint_10_{o}_{day}")


        #Constraint (15)
        for o in self.O_d[day]:
            #if there are requests on day d with skills compatible with operator o in the afternoon
            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.afternoon_requests if self.D_i[i] == day):
                e_o = self.e_o[o]
                self.sub_models[day].addConstr(w_hat[e_o, o, 1] <= (21.5*60 + 30)*y[o, 1], name = f"constraint_11_{o}_{day}")


        #Constraint (16 - 17)
        for o in self.O_d[day]:
            #Create the constraints only if the day is the one we are considering in the subproblem
            compatible_requests = [i for i in R_d if set(self.K_i[i]) <= set(self.K_o[o])]
            for i in compatible_requests:
                for j in compatible_requests:
                    if i != j and self.S_i[i] == self.S_i[j]:
                        self.sub_models[day].addConstr(w[i, o] + self.T_i[i] + self.tau[self.P_i[i], self.P_i[j]] + d_io[j, o] <= w[j, o] + M * (1 - x[i, j, o]), name=f"constraint_16_{i}_{j}_{o}_{day}")
                        self.sub_models[day].addConstr(w[i, o] + self.T_i[i] + self.tau[self.P_i[i], self.P_i[j]] + d_io[j, o] >= w[j, o] - M * (1 - x[i, j, o]), name=f"constraint_17_{i}_{j}_{o}_{day}")
                        
        
        #Constraint (18) link d and u
        for i in R_d:
            for o in self.O_d[day_index]:
                if set(self.K_i[i]) <= set(self.K_o[o]):
                    self.sub_models[day].addConstr(d_io[i, o] <= M * u[i, o], name = f"constraint_18_{i}_{o}")


        #Constraint (19)
        for o in self.O_d[day]:
            #Create the constraints only if the day is the one we are considering in the subproblem
            compatible_requests = [i for i in R_d if set(self.K_i[i])<= set(self.K_o[o])]
            for i in compatible_requests:
                b_o = self.b_o[o]
                if i in self.morning_requests:
                    self.sub_models[day].addConstr(w_hat[b_o, o, 0]  <= w[i, o] + M * (1 - x[b_o, i, o]), name = f"constraint_19_{i}_{o}")
                else:
                    self.sub_models[day].addConstr(w_hat[b_o, o, 1]  <= w[i, o] + M * (1 - x[b_o, i, o]), name = f"constraint_19_{i}_{o}")



        #Constraint (20)
        for o in self.O_d[day]:
            #Create the constraints only if the day is the one we are considering in the subproblem
            compatible_requests = [i for i in R_d if set(self.K_i[i])<= set(self.K_o[o])]
            for i in compatible_requests:
                e_o = self.e_o[o]
                #if request i is in the morning session
                if i in self.morning_requests:
                    self.sub_models[day].addConstr(w[i, o] + self.T_i[i] <= w_hat[e_o, o, 0] + M * (1 - x[i, e_o, o]), name = f"constraint_20_{i}_{o}_{day}")
                else:
                    self.sub_models[day].addConstr(w[i, o] + self.T_i[i] <= w_hat[e_o, o, 1] + M * (1 - x[i, e_o, o]), name = f"constraint_20bis_{i}_{o}_{day}")



        #Constraint (21)
        for o in self.O_d[day]:
            compatible_requests = [i for i in R_d if set(self.K_i[i])<= set(self.K_o[o])]
            for i in compatible_requests:
                self.sub_models[day].addConstr(self.alfa_i[i]*u[i, o] <= w[i, o], name = f"constraint_21_{i}_{o}")
                self.sub_models[day].addConstr(w[i, o] <= self.beta_i[i]*u[i, o], name = f"constraint_21bis_{i}_{o}")


        #Constraint (23)
        for s in self.S:
            for o in self.O_d[day]:
                self.sub_models[day].addConstr(y[o, s] <= gp.quicksum(u[i, o] for i in R_d if self.S_i[i]== s), name = f"constraint_23_{o}_{day}_{s}")
           


        
        #####VALID INEQ######

        # VALID INEQ 25: MOST (Minimum Operators required at the Same Time) lower bound
        for s_idx, (s_reqs, start, end) in enumerate([(self.morning_requests, 7*60, 12.5*60), 
                                                    (self.afternoon_requests, 16*60, 22*60)]):
            R_ds = [i for i in s_reqs if self.D_i[i] == day]
            if R_ds:
                gamma = 5
                m, M_matrix = self.MOST(R_ds, start, end, gamma)
                #print(f"Day {d}, Session {s_idx}: MOST lower bound = {m}")
                n_slots = int((end - start) // gamma)
                compatible_operators = [o for o in self.O_d[day] if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in R_ds)]
                for t in range(n_slots):
                    self.sub_models[day].addConstr(gp.quicksum(y[o, s_idx] for o in compatible_operators) >= 
                                        gp.quicksum(M_matrix[i, t] * z[i] for i in R_ds), name=f"most_lb_{day}_{s_idx}_{t}")
    
        

        # Valid inequalities (27) (Temporal orderings: time of departure of operator must be less than time of arrival of operator for each session of each day)
        for o in self.O_d[day]:
            #if there are requests on day d with skills compatible with operator o
            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.R if self.D_i[i] == day):
                b_o = self.b_o[o]
                e_o = self.e_o[o]
                self.sub_models[day].addConstr(w_hat[b_o, o, 0] <= w_hat[e_o, o, 0], name = f"constraint_12_{o}_{day}_0")
                self.sub_models[day].addConstr(w_hat[b_o, o, 1] <= w_hat[e_o, o, 1], name = f"constraint_12_{o}_{day}_1")

        



        #----OBJECTIVE FUNCTION-----
        for s in self.S:
            self.sub_models[day].addConstr(routing_cost[s] >= self.rho * gp.quicksum(x[i, j, o]*self.tau[self.P_i[i], self.P_i[j]] for o in self.O_d[day] for i in R_d for j in R_d if set(self.K_i[i]) <= set(self.K_o[o]) and set(self.K_i[j]) <= set(self.K_o[o]) and self.S_i[i] == self.S_i[j] and self.S_i[i] == s and i != j), name = f"routing_cost_{s}_{day}")
            self.sub_models[day].addConstr(idle_cost[s] >= self.delta * gp.quicksum(d_io[i, o] for i in R_d for o in self.O_d[day] if set(self.K_i[i]) <= set(self.K_o[o]) and self.S_i[i] == s), name = f"idle_cost_{s}_{day}")
            self.sub_models[day].addConstr(unserved_cost[s] >= self.sigma * gp.quicksum((1 - z[i]) * self.T_i[i] * self.Q_i[i] for i in R_d if self.S_i[i] == s), name = f"unserved_cost_{s}_{day}")

        #Set the objective function for the subproblem is only the rounting cost
        self.sub_models[day].setObjective(sum(routing_cost[s] for s in self.S) + sum(idle_cost[s] for s in self.S) + sum(unserved_cost[s] for s in self.S), GRB.MINIMIZE)

        self.sub_models[day].setParam('Threads', n_threads)
        self.sub_models[day].setParam('TimeLimit', time_limit)
       



    def optimize(self, n_threads:int, time_limit:int):
            
        """
        This method optimizes the model
        """
        

        time_start = time.time()

        time_for_each = time_limit / 7

        if self.n_sample != len(self.R):
            self.subsample_data(n_sample=self.n_sample, seed=self.seed)

        skipped_days = []
        for day in self.D:
            R_d = [i for i in self.R if self.D_i[i] == day]
            if not R_d:
                print(""*5)
                print("----"*50)
                print("No requests for day", day, ". Skipping optimization for this day.")
                print("----"*50)
                print(""*5)
                skipped_days.append(day)
                continue
            try:
                print(""*5)
                print("----"*50)
                print(f"Optimizing subproblem for day {day} with {len(R_d)} requests and {len(self.O_d[day])} operators.")
                print("----"*50)
                print(""*5)
                self.initialize_sub(n_threads, time_for_each, day)
                self.sub_models[day].optimize()
            
            except gp.GurobiError as e:
                if e.errno == 10001:
                    print(f"Model of day {day} terminated due to insufficient memory.")
            
            except Exception as e:
                print(f"An error occurred while optimizing the model for day {day}: {e}")
                print(f"Error message: \n {str(e)}")
                continue
        
        try:
            #Print the optimal solution        
            idle_cost = sum(self.sub_models[day].getVarByName(f"idle_cost_{s}").x for s in self.S for day in self.D if day not in skipped_days)
            routing_cost = sum(self.sub_models[day].getVarByName(f"routing_cost_{s}").x for s in self.S for day in self.D if day not in skipped_days)
            unserved_cost = sum(self.sub_models[day].getVarByName(f"unserved_cost_{s}").x for s in self.S for day in self.D if day not in skipped_days)

            #Compute the real overtime cost
            w_hat_values = {}
            init_shift_o = {}
            working_time = {o: 0 for o in self.O}
            init_shift = {o: 0 for o in self.O}
            end_shift = {o: 0 for o in self.O}
            for d in self.D:
                for o in self.O_d[d]:
                    #if there are requests on day d with skills compatible with operator o
                    if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.R if self.D_i[i] == d):
                        for s in self.S:
                            R_s = [i for i in self.R if self.D_i[i] == d and self.S_i[i] == s]
                            sub_u_io = {(i, o): self.sub_models[d].getVarByName(f"u_{i}_{o}").x for i in R_s for o in self.O_d[d] if set(self.K_i[i]) <= set(self.K_o[o])}
                            if any(sub_u_io[i, o] == 1 for i in R_s):
                                sub_w_io = {(i, o): self.sub_models[d].getVarByName(f"w_{i}_{o}").x for i in R_s for o in self.O_d[d] if set(self.K_i[i]) <= set(self.K_o[o])}
                                init_shift[o] = min(sub_w_io[i, o] for i in R_s if sub_u_io[i, o] == 1)
                                end_shift[o] = max(sub_w_io[i, o] + self.T_i[i] for i in R_s if sub_u_io[i, o] == 1)
                            else:
                                init_shift[o] = 0
                                end_shift[o] = 0
                            working_time[o] += end_shift[o] - init_shift[o]
            

            overtime_cost = sum(self.C_o[o]/60 * max(0, working_time[o] - self.H_o[o]*60) for o in self.O)
            total_cost = routing_cost + idle_cost + overtime_cost + unserved_cost
            
            print(""*5)
            print("-----Optimization Results-----")
            print(f"Total cost: {total_cost:.2f}")
            print(f"Routing cost: {routing_cost:.2f}")
            print(f"Idle cost: {idle_cost:.2f}")
            print(f"Overtime cost: {overtime_cost:.2f}")
            print(f"Unserved cost: {unserved_cost:.2f}")
            print(f"Total time taken: {(time.time() - time_start):.2f} seconds")
        

        except gp.GurobiError as e:
            if e.errno == 10001:
                print(f"At least a sub model terminated due to insufficient memory before a solution could be found.")
        
        except Exception as e:
            print(f"An error occurred while retrieving the solution: {e}")
            print(f"Error message: \n {str(e)}")
        
        
        


    


            
           



    
   