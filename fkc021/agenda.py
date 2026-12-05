"""Use the existing witness agenda for early and deferred replay."""
from copy import deepcopy

from fkc020.witness import Agenda, decode


def advance(agenda, limit):
    while agenda.queue and len(agenda.events) < limit and agenda.known != agenda.upper:
        a,b = agenda.queue.popleft()
        agenda.apply(a,b,"explore",limit)


def begin(seeds, upper, primitive, budget):
    agenda = Agenda(seeds,upper,primitive)
    advance(agenda,budget//3)
    return agenda


def branch(prefix, recipes, use_replay, budget):
    agenda = deepcopy(prefix, {id(prefix.operation):prefix.operation})
    return finish(agenda,recipes,use_replay,budget)


def finish(agenda, recipes, use_replay, budget):
    incomplete = agenda.known != agenda.upper and len(agenda.products) != len(agenda.values)**2
    tried = agenda.replay(recipes,len(agenda.events)+budget//3) if use_replay and incomplete else []
    advance(agenda,budget)
    return read(agenda,tried)


def early(seeds, upper, primitive, recipes, budget):
    agenda = Agenda(seeds,upper,primitive)
    tried = agenda.replay(recipes,budget//3)
    advance(agenda,budget)
    return read(agenda,tried)


def read(agenda,tried):
    certificate = ("upper" if agenda.known == agenda.upper else
                   "closure" if len(agenda.products)==len(agenda.values)**2 else None)
    return {"mask": format(agenda.known,"x"), "certificate": certificate,
            "work": len(agenda.events), "replay_work": sum(e[3]=="replay" for e in agenda.events),
            "dependent_states": agenda.dependent_exploration, "tried": tried, "events":agenda.events}


def utility(outcome):
    return outcome["certificate"] is not None, int(outcome["mask"],16).bit_count()


def contrast(fresh,replay):
    a,b = utility(fresh),utility(replay)
    return int(b>a)-int(a>b)


def inspect(expression, agenda):
    if isinstance(expression,int):
        return agenda.seeds[expression % len(agenda.seeds)],0
    a,m = inspect(expression[0],agenda)
    b,n = inspect(expression[1],agenda)
    found = agenda.products.get((a,b))
    return found,m+n+(found is not None)


def feature_vector(agenda, compiled):
    information = [inspect(x,agenda) for x in compiled]
    distinct = len(set(agenda.seeds))
    witnessed = agenda.known.bit_count()
    return [len(agenda.seeds), distinct, witnessed-distinct, (agenda.upper & ~agenda.known).bit_count(),
            sum(out is not None for out,_ in information), sum(n for _,n in information)]


def preparations(recipes):
    return [decode(x) for x in recipes]
