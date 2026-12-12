"""Independent syntax census by stack programs, and prefix accessibility by minimax cuts."""
from collections import Counter
from functools import lru_cache
from itertools import combinations,product
from fkc053 import lambda_check as L
from fkc053.verify import need
from .catalogue import H,reduce_pair


def programs(n):
    for positions in combinations(range(2*n-1),n):
        bits=[j in positions for j in range(2*n-1)];height=0
        for push in bits:
            height+=1 if push else -1
            if height<1:break
        else:
            need(height==1,"wrong stack height")
            yield bits


@lru_cache(maxsize=150000)
def verified_application(a,b):
    t=("A",a,b)
    # Use the censor flag only to decide whether to charge the entire
    # unclaimed residual. Every normalization benefit needs its own proof.
    v,yes=reduce_pair(a,b)
    if not yes:
        need(v==t,"changed residual");return t,False
    normal=L.norm(t)
    need(v==normal,"unverified control value")
    return normal,True


def check_grammar(names,expected):
    primitives=[L.S,L.K]
    def words(n):
        for seq in product(primitives,repeat=n):yield 0,seq
        for seq in product(primitives,repeat=n-1):
            for i in range(n):
                for name in names:yield 1,seq[:i]+(name,)+seq[i:]
    for n in range(1,H+1):
        seen=[Counter(),Counter()]
        for mask in programs(n):
            for charge,seq in words(n):
                stack=[];k=0
                for push in mask:
                    if push:stack.append((seq[k],True));k+=1
                    else:
                        r=stack.pop();l=stack.pop();stack.append(verified_application(l[0],r[0]))
                need(k==n and len(stack)==1,"bad stack program")
                seen[charge][stack[0]]+=1
        need(seen==expected[n],"missed a control expression")
    return True


def threshold(rows,alphabet):
    # E[m][i]: earliest prefix containing a complete (not necessarily
    # chronologically nested) proof tree of exactly m leaves for i.
    end=len(rows);e=[{},dict.fromkeys(alphabet,-1)]
    for n in range(2,H+1):
        row={}
        for j,(a,b,y) in enumerate(rows):
            if y is None:continue
            for k in range(1,n):
                if a in e[k] and b in e[n-k]:
                    latest=max(j,e[k][a],e[n-k][b])
                    if latest<row.get(y,end):row[y]=latest
        e.append(row)
    def at(t,entity):
        return next((n for n in range(1,H+1) if e[n].get(entity,end)<t),None)
    return at


def check_tree(ld,alphabet,tree,cut,closed):
    if type(tree) is int:
        need(tree in alphabet,"undiscovered leaf");return tree,1
    j,left,right=tree
    a,m=check_tree(ld,alphabet,left,cut,closed)
    b,n=check_tree(ld,alphabet,right,cut,closed)
    need(0<=j<cut and m+n<=H and ld.rows[j][:2]==(a,b),"changed or future receipt")
    v=ld.rows[j][2]
    need(v is not None and L.norm(("A",closed(a),closed(b)))==closed(v),"incorrect receipt")
    return v,m+n


def validate_catalogue(d):
    need(len(d["parts"])==2*H and len(d["names"])==len(set(d["names"]))==d["size"],"missing grammar parts")
    for index,part in enumerate(d["parts"]):
        n,c=divmod(index,2)
        need(part["leaves"]==n+1 and part["charge"]==c and
             sum(k for t,flag,k in part["terms"])==d["cardinalities"][n][c] and
             all(type(flag) is bool and k>=1 for t,flag,k in part["terms"]),"bad subset count")
    return True
