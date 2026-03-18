from .operatorP import Operator

#This class implements the operator node of the logistic network
#cna be of type="ob" or type="oe"
class OperatorNode:
    def __init__(self, name:str, type: str, operator: Operator):
        self.name = name
        self.type = type
        self.operator = operator
    
        

    
