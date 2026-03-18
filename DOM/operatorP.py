#This Class represent the operator object
#Which is a professional responsible to erogate services to patients
class Operator:
    def __init__(self, id: int, name: str, surname:str, address:str, city:str, country:str, zip_code:int, skills:list, hourly_rate:float, max_weekly_hours:int, available_days: list = []):
        self.id = id
        self.name = name
        self.surname = surname
        self.address = address
        self.city = city
        self.country = country
        self.zip_code = zip_code
        self.skills = skills
        self.hourly_rate = hourly_rate
        self.max_weekly_hours = max_weekly_hours
        self.available_days = available_days
        
        #---DECISION ATTRIBUTES----
        #The weekly scheduled services that the operator is going to erogate
        #is a list of service objects with all the information of the service
        self.services = None
