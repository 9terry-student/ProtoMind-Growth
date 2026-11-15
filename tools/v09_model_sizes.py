"""Account separately for preserved knowledge and learned residual coefficients."""
from pathlib import Path
import numpy as np
from track_b_origin.persistence import write_json
from track_b_v09.experiment import restore

def main():
    out=Path('results/v09_confirmation');rows=[]
    for index in range(5):
        learner=restore(out/'checkpoints'/f'm{index}_growth.pt')['learner']
        rows.append(dict(model=index,backbone_parameters=sum(p.numel() for p in learner.base.model.net.parameters()),
            inherited_cells=len(learner.base.cells),inherited_edges=len(learner.base.edges),
            inherited_cell_coefficients=sum(c.coefficients.size for c in learner.base.cells),
            inherited_edge_coefficients=sum(np.asarray(e.coefficients).size for e in learner.base.edges),
            new_residual_parameters=learner.budget()['parameters'],initial_residual_parameters=learner.initial_parameters))
    write_json(out/'model_sizes.json',rows);print(rows)

if __name__=='__main__':main()
