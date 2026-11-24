"""Evaluator-side interactive calibration for the exploratory failure-memory study."""
import json
import sys
from ..evaluator import Server


class CalibrationServer(Server):
    def __init__(self):
        super().__init__()
        self.menu = None

    def handle(self,r):
        if r["op"]=="menu":
            x = self.world.rng(1501).uniform(-1.15,1.15,(24,4))
            self.menu=[{"x":v.tolist(),"a":i%3} for i,v in enumerate(x)]
            return {"inputs":self.menu}
        if r["op"]=="challenge":
            row = self.menu[r["index"]]
            w=self.world
            y=w.truth(r["stage"],row["x"],row["a"])+w.rng(1700+r["index"]).normal(0,.035,2)
            return {"y":y.tolist()}
        return super().handle(r)


def main():
    rpc=CalibrationServer()
    for line in sys.stdin:
        try:
            reply={"ok":True,"data":rpc.handle(json.loads(line))}
        except Exception as error:
            reply={"ok":False,"error":repr(error)}
        print(json.dumps(reply,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
