"""A tiny passive, invented crossing of the observer interfaces; no Core."""
from hashlib import sha256
import json
from .texture import audit_texture
from .fragments import trace
from .preimages import inventory
from .material import count


def case():
    shapes = [(0,), ((1,),), (((1,),),), ((0, 0),), ((0,),),
              (((0, 1),),), (((0, (0, 1)),),), ((((0, (0, 1)), 0),),)]
    codes = {2: ["l", ["l", ["a", ["s", [0]], ["q", 1]]]],
             3: ["l", ["l", ["a", ["q", 0], ["s", [0, 0]]]]],
             4: ["l", ["l", ["a", ["s", [0, 0]], ["q", 0]]]]}
    cuts = {0: dict(procedures={str(f): dict(learner=dict(code=c, guard=None))
                                for f, c in codes.items()})}

    def event(f, argument, answer, step):
        sig = sha256(json.dumps([codes[f], None], separators=(",", ":")).encode()).hexdigest()
        fake = str(answer) * 64
        return dict(at=[1, f - 1, step], row=10 + f, pair=[f, argument], answer=answer,
                    direct=True, kind="DIRECT", status="ANSWER", fresh=True,
                    receipt=[[f, argument], answer, 10 + f, "ANSWER", "DIRECT", fake],
                    program=dict(signature=sig), assembly=["available", fake, True, True],
                    returned=fake)

    src, obs, later = event(2, 0, 5, 3), event(3, 5, 6, 2), event(4, 6, 7, 2)
    row = dict(t=1, ep=2, slot=[1, 2], cut=0, lot="A", chosen="A", width=1,
               applied=True, immediate=True, hit=True, contact=True,
               source_event=src, measurement=obs, later=[later], predicted=obs["returned"],
               source=[1, 3, 12, src["receipt"][-1], 2, 5], source_pair=[2, 0], root=[3, 5],
               options={"A": dict(candidate=True, f=3, program=obs["program"]["signature"]),
                        "C": dict(candidate=True)}, voted=["single"], correct=[])
    register = dict(episodes=[row], counts=dict(n_A=1, immediate_A=1, declared_new_A=1,
                                                 n_C=0, immediate_C=0, declared_new_C=0))
    texture = audit_texture(register, shapes, cuts)
    pieces = trace(texture, register, shapes, cuts)
    old = inventory(pieces, shapes)
    summary = count(texture, pieces, old, 8)
    assert summary["counts"] == dict(vector=1, transported=0, assembled=1, interior=1,
                                     unique=1, third=1, rebuilt=1, carried=0)
    assert summary["groups"]["A"]["next_episode"] == 1
    assert not any(summary["groups"]["C"].values())
    old["records"][0]["pieces"][0]["old"] = 5
    try:
        count(texture, pieces, old, 8)
    except AssertionError:
        pass
    else:
        raise RuntimeError("birth cutoff not enforced")
    print("invented direct chain and future-witness refusal passed")


if __name__ == "__main__":
    case()
