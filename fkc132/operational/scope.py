from .formation import canonical,checksum,exact,joint

def try_images(refutations,tools,limit,seen,joinable,test,checks,decisions):
    from .core import _orient_law,_eq_key_pair,_subst_pat_int,_psize,pat_has_primitive_ks
    # A failed claim is never an asserted premise. Only its literal supplies
    # a new test candidate. One call at most, including ordinary screening.
    log=[]
    for rc in refutations or ():
        if rc.get("source")!="inquiry_contrast":continue
        l,r=rc["lhs"],rc["rhs"];h=rc["head"]
        exact(0<=h<len(tools)and rc["nvars"]==1 and
              rc["status"]=="EMPIRICALLY_REJECTED" and _psize(l)+_psize(r)>5,
              "legacy collision or invalid image")
        item=dict(parent=joint((l,r)),receipt=rc["receipt"],head=h,candidate=None,screen=None)
        log.append(item)
        pair=_orient_law(*(_subst_pat_int(x,{0:[h,["V",0]]}) for x in (l,r)))
        if pair is None:
            item["status"]="NO_ORIENTATION";continue
        a,b,n=pair
        exact(n==1 and max(_psize(a),_psize(b))<=int(limit) and
              not any(pat_has_primitive_ks(x,tools)for x in (a,b)),"not an allowed scoped candidate")
        item["candidate"]=joint((a,b))
        if _eq_key_pair(a,b)in seen:item["status"]="SEEN";continue
        if joinable(a,b):item["status"]="JOINABLE";continue
        d0=decisions.copy();g0=checks.copy()
        v=test(a,b,n,"refutation_spec",{"parent_laws":[],"parent_refuted":[l,r],
             "parent_refuted_support":rc["support"],"spec_tool_idx":h,"empirical_receipt":rc["receipt"],
             **({"role_receipt":rc["receipt"]} if rc.get("replacement") else {})})
        gate=[k for k,x in checks.items() if x!=g0[k]]
        delta=[k for k,x in decisions.items() if x!=d0[k]]
        exact(len(gate)<=1 and len(delta)<=1 and bool(gate or delta) and v==(delta==["PROVED"]),
              "unlogged resolution")
        item["status"]=delta[0]if delta else "SCREENED"
        if gate:item["screen"]=gate[0]
    return log
