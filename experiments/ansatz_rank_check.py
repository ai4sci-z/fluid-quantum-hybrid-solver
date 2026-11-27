"""Rigorous necessary-rank test for the real Ry-CNOT-chain-Ry ansatz.

Before the ascending chain, the state is a product. Across each contiguous cut,
exactly one CNOT crosses the cut. Its operator Schmidt rank is 2, so the output
state's Schmidt rank is at most 2. Local gates do not increase that rank. Thus
sqrt(sum(s[2:]**2)) is a lower bound on Euclidean error for an unnormalised
rank-2 approximation of the target tensor, and also a valid (weaker) bound for
the normalised ansatz. A zero bound does not establish representability.
"""
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]


def run(output):
    records=[]
    for n in [4,8,16]:
        q=int(np.log2(n))
        y=np.arange(1,n+1)/(n+1)
        target=y*(1-y)
        target/=np.linalg.norm(target)
        cuts=[]
        for cut in range(1,q):
            values=np.linalg.svd(target.reshape(2**cut,-1),compute_uv=False)
            cuts.append({"cut_after_qubits":cut,"schmidt_values":values.tolist(),
                         "state_l2_lower_bound":float(np.linalg.norm(values[2:]))})
        records.append({"n":n,"qubits":q,"cuts":cuts,
                        "state_l2_lower_bound":max(c["state_l2_lower_bound"] for c in cuts)})
    payload={"assumptions":"Product input, one ascending nearest-neighbour CNOT chain, local Ry gates before and after; computational amplitude order q0=MSB",
             "bound":"Eckart-Young distance to Schmidt rank <=2 across each contiguous cut; valid necessary condition, not a sufficient representation test",
             "records":records}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n")
    return records

if __name__=='__main__':
    for item in run(ROOT/'验证结果'/'优化预算研究'/'schmidt_bounds.json'):
        print(item['n'],item['state_l2_lower_bound'])
