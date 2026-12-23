class Controller:
    def __init__(self,layout):
        self.layout=layout
    def prefix(self,obs,tick,last):
        pass
    def step(self,obs,tick,last):
        raise NotImplementedError
