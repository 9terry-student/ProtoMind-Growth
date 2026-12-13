"""Durable, directly readable seals separate from the training control."""
from .source import ROOT
HOME=ROOT.parents[1]/'fkc106-machine'
def physical(p):
    if not p.is_file() or p.is_symlink():raise ValueError("missing durable source")
    return p.read_bytes()
def results(c):
    return ROOT/'results'
def check_pair(source,dest):
    raise ValueError("no dangling source accepted")
