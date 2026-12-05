"""Close an anchored family under actions certified by the learned theorem."""
from hashlib import sha256


class Cutoff(Exception):
    """An exact certificate cannot be issued within the registered bounds."""


def semantic_digest(rows,width):
    digest = sha256()
    step = (width+7)//8
    for row in sorted(rows):
        for v in row:
            digest.update(v.to_bytes(step,"little"))
    return digest.hexdigest()


def enumerate_actions(roots,primitive,merge,side,limit,cap):
    per_anchor = [{} for _ in roots]
    used = [[] for _ in roots]
    proofs,agenda,global_rows = [],[],{}
    counts = {"primitive_effects":0,"abstract_merges":0,"redundant_effects":0}

    def save(i,row,proof):
        if row in per_anchor[i]:
            return
        new_global = row not in global_rows
        if new_global and len(global_rows)==cap:
            raise Cutoff("state_cutoff")
        index = len(proofs)
        proofs.append(proof)
        per_anchor[i][row] = index
        if new_global:
            global_rows[row] = index
            agenda.append(row)

    def charge(category):
        if counts["primitive_effects"]+counts["abstract_merges"]==limit:
            raise Cutoff("work_cutoff")
        counts[category] += 1

    for i,root in enumerate(roots):
        save(i,root,i)
    status = "complete"
    try:
        for z in agenda:
            for i,root in enumerate(roots):
                charge("primitive_effects")
                effect = primitive(root,z)
                known = per_anchor[i]
                if effect in known:
                    counts["redundant_effects"] += 1
                    continue
                right = global_rows[z]
                used[i].append(right)
                for u,left in list(known.items()):
                    charge("abstract_merges")
                    candidate = merge(u,effect)
                    body = [left,right] if side==0 else [right,left]
                    save(i,candidate,body)
    except Cutoff as e:
        status = e.args[0]

    result = {"status":status,"states":len(global_rows),
              "fiber_sizes":[len(v) for v in per_anchor],"counts":counts,
              "installed_effects":[len(v) for v in used]}
    if status=="complete":
        result["certificate"] = {"proofs":proofs,"effects":used}
    return result,global_rows
