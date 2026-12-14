"""Read-only view for the inherited checksum. No mutation or in-place cleaning."""

def omit(obj):
    if isinstance(obj,dict):
        result={};keep=True
        for k,v in obj.items():
            if "wall" in str(k):
                keep=False
                continue
            u=omit(v);result[k]=u;keep=keep and u is v
        return obj if keep else result
    if isinstance(obj,list):
        result=[];keep=True
        for v in obj:
            u=omit(v);result.append(u);keep=keep and u is v
        return obj if keep else result
    return obj
