import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'module'))
from controller import Policy

class Controller:
    def __init__(self,layout):
        self.engine=Policy(layout)
    def prefix(self,obs,tick,last):
        p=self.engine
        p.observe(obs)
        p.last_target=last.copy()
        p.second_started=None
        p.act(obs)
    def step(self,obs,tick,last):
        p=self.engine
        if p.second_started is None:
            p.second_started=tick-1
            p.mode='second_observe'
            p.first_retention_tick=tick-1
        p.observe(obs)
        p.last_target=last.copy()
        a=p.act(obs)
        return a,bool(getattr(p.mesh,'release_authorized',False)),bool(p.second_finished)
