#This class represents a project (patient)
#Which is a person that needs to receive services from operators
#The project has a list of services that are the services that the patient needs to receive
#and a weekly revenue in the case the patient is accepted by the company

class Project:
    def __init__(self, id: int, name: str, surname:str, address:str, city:str, country:str, zip_code:int, weekly_revenue:float):
        self.id = id
        self.name = name
        self.surname = surname
        self.address = address
        self.city = city
        self.country = country
        self.zip_code = zip_code
        
        self.weekly_revenue = weekly_revenue

        
        #The weekly scheduled requests that the patient is going to receive
        #This list is going to be filled once data is read from the csv file
        self.requests = None

        #---DECISION ATTRIBUTES----
        #Boolean variable that indicates if the patient is accepted by the company
        self.accepted = False

       
    

    def __str__(self):
        return f"Project {self.name} {self.surname} with id {self.id} is accepted: {self.accepted}"
    
