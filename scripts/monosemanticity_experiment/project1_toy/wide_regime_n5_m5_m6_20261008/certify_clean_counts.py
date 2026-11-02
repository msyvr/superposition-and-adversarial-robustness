"""Rational interval signs for exact Gram entries, no floating-point ties."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
lo=F(2236067977499789,10**15);hi=F(2236067977499790,10**15)
assert lo*lo<5<hi*hi
def counts(weight):
 total=[0]*6;ties=0
 for b in product([0,1],repeat=5):
  for i in range(5):
   constant=F(b[i])-F(1,2);radical=F(0)
   for j in range(5):
    if j==i or not b[j]:continue
    distance=min((i-j)%5,(j-i)%5)
    if distance==1:constant-=weight/4;radical+=weight/4
    else:constant-=weight/4;radical-=weight/4
   if radical>=0:l=constant+radical*lo;u=constant+radical*hi
   else:l=constant+radical*hi;u=constant+radical*lo
   if constant==0 and radical==0:positive=False;ties+=1
   else:
    assert l>0 or u<0,'interval does not certify sign'
    positive=l>0
   total[sum(b)]+=int(positive!=bool(b[i]))
 return total,ties
over,t=counts(F(3,4));pent,pt=counts(F(1));assert over==[0,0,10,5,10,5] and t==0
p=F(1,5);prisk=sum(F(c)*p**k*(1-p)**(5-k) for k,c in enumerate(pent));assert prisk==F(281,625)
out=dict(status='rational interval sign certificate',sqrt5_lower=str(lo),sqrt5_upper=str(hi),overlap_error_counts=over,overlap_ties=t,pentagon_error_counts=pent,pentagon_ties=pt,pentagon_clean_p02_exact=str(prisk),pentagon_clean_p02=float(prisk))
(Path(__file__).parent/'CLEAN_SIGN_CERTIFICATE.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
