"""Descriptive deduplication of independently certified prediction targets."""
import argparse,json
from pathlib import Path
from fkc053.verify import need
from fkc054.run import checksum


def describe(cohort):
    d=Path('fkc071/results');a=d/f'{cohort}_transport_bank.json'; source=json.loads(a.read_bytes())
    q=json.loads((d/f'{cohort}_prior_certification.json').read_bytes())
    need(q['status']=='PASSED' and q['transport_bank_sha256']==checksum(a) and q['certificates']==source['certificates'],'not the independently certified bank')
    def target(x):return tuple(sorted(map(tuple,x['missing_actual_E_root_pairs'])))
    rows=[]
    for r in source['lineages']:
        x=r['prior_transports'];derived=[w for w in x if all(f>=2 for f,_ in target(w))]
        rows.append({'seed':r['seed'],'context_inequality_certificates':len(x),'distinct_certified_contexts':len({v['context_signature'] for v in x}),
                     'distinct_unordered_exact_native_root_pairs':len({target(v) for v in x}),
                     'occurrences_with_two_nonprimitive_function_eids':len(derived),
                     'distinct_root_pairs_with_two_nonprimitive_function_eids':len({target(v) for v in derived})})
    return {'scope':'descriptive_dedup_by_exact_missing_native_root_pair_not_registered_H1',
            'cohort':cohort,'independent_transport_bank_sha256':checksum(a),'lineages':rows}

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('cohort');q=a.parse_args();print(json.dumps(describe(q.cohort),indent=2))
