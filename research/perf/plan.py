"""Emit the fixed paper-scale work queue. The unit of generation is one complete subject/split/ROI."""
import csv
import sys
from collections import Counter
from itertools import product

subjects=['sub-01','sub-03','sub-05','sub-06','sub-07']
primary=['replication','tau',*(f'cluster_k5_{j}' for j in range(5))]
encoder_splits=[*primary,'ood',*(f'random_{j}' for j in range(5))]
fields=['kind','worker','subject','split','target','first_seed','stop_seed']
def plan():
    rows=[]
    for i,(s,split) in enumerate(product(subjects,encoder_splits)):
        rows.append(('fit',i%3,s,split,'','',''))
    for i,(s,split,target) in enumerate(product(subjects,primary,['face','scene','body','text'])):
        rows.append(('generate',i%3,s,split,target,0,1000))
    assert len(set(x[0:1]+x[2:5] for x in rows))==205
    assert Counter(r[1] for r in rows if r[0]=='generate')=={0:47,1:47,2:46}
    return rows

if __name__=='__main__':
    writer=csv.writer(sys.stdout,delimiter='\t',lineterminator='\n')
    writer.writerow(fields)
    writer.writerows(plan())
