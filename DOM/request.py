from datetime import time
from .project import Project



#This class represents a request of service associated to a patient,
#to a list of operators and to a list of required skills
class Request:
    def __init__(self, id: int, project: Project, skills: list, duration: int, min_time_begin: time, max_time_begin: time, day:int, n_operators_required:int):
        self.id = id
        self.project = project
        self.skills = skills
        self.duration = duration
        self.min_time_begin = min_time_begin
        self.max_time_begin = max_time_begin
        self.day = day
        self.n_operators_required = n_operators_required
        #---DECISION ATTRIBUTES----
        #The operators that are assigned to the request and the session
        self.operators = None
        self.session = None


    def __str__(self):
        return f"Request {self.id} for project {self.project_id} assigned to operator {self.assigned_operator}"