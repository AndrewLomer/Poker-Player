"""Model-free check of a preflop policy where the hidden cards are identified: facing an all-in.

    python scripts/check_policy_allin.py models/policy_v4 [models/policy_v5_both ...]

A call of an all-in is shown iff the hand reaches showdown (~always; PokerStars data ~64%), whatever the
cards, so per class: call rate ~= shown calls / (sum over rows of prior(c) * site shown rate). Uses each
player's first preflop decision on all splits of cards_v2_preflop (6,000 files) and prints data vs model.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
from train_cards import Prep
from train_policy import FIRST_ONLY, PolicyNet, load, run, to_gpu

from poker_player.cards import CLASS_PRIOR, NAME_TO_CLASS

dm=json.load(open('data/processed/cards_v2_preflop/meta.json')); cols=dm['columns']; k=len(cols); cats=dm['categories']
FIRST_ONLY.update(on=True,col=cols.index('hero_acted_this_street'))
D=[load(Path('data/processed/cards_v2_preflop'),s,k,dm['rows'][s]) for s in ['train','val','test']]
d={kk:np.concatenate([x[kk] for x in D]) for kk in D[0]}; del D
sel=d['X'][:,cols.index('call_is_allin')]==1
d={kk:v[sel] for kk,v in d.items()}; n=len(d['y'])
site=d['X'][:,cols.index('site')].astype(int)
# per-site P(shown | called all-in): card-independent if shown iff the hand reaches showdown
s_site=np.array([((d['cls']>=0)&(d['y']==1)&(site==j)).sum()/max(((d['y']==1)&(site==j)).sum(),1) for j in range(len(cats['site']))])
s_row=s_site[site]
print(f'first decisions facing an all-in call: {n:,} rows; call rate {np.mean(d["y"]==1):.3f}; shown rate of calls by site', dict(zip(cats['site'],s_site.round(2))))
res={}
for M in sys.argv[1:]:
    meta=json.load(open(f'{M}/meta.json')); prep=Prep.__new__(Prep)
    for kk,v in meta['prep'].items(): setattr(prep,kk,np.asarray(v) if kk in('mean','std') else v)
    a=meta['args']; m=PolicyNet(meta['n_num'],prep.cat_sizes,a['hidden'],a['layers'],g_form=a.get('g_form','free')).cuda()
    m.load_state_dict(torch.load(f'{M}/model.pt'),strict=False)
    Pi=np.concatenate([run(m,to_gpu({kk:v[i:i+50000] for kk,v in d.items()},prep,cols,'cuda'))[0].cpu().numpy() for i in range(0,n,50000)])
    res[M]=Pi
print(f'{"hand":5s} {"dealt":>6s} {"shown calls":>11s} {"data call%":>10s} (95% CI)  ' + '  '.join(f'{Path(M).name} call%' for M in res))
for h in ['AA','KK','QQ','JJ','TT','AKs','AKo','AQs','AQo','99','A5o','72o']:
    c=NAME_TO_CLASS[h]; exp=(CLASS_PRIOR[c]*s_row).sum(); k_=int(((d['cls']==c)&(d['y']==1)).sum())
    lo,hi=[max(q,0)/exp for q in (k_-1.96*np.sqrt(k_),k_+1.96*np.sqrt(k_))]
    print(f'{h:5s} {CLASS_PRIOR[c]*n:6.0f} {k_:11d} {k_/exp*100:9.0f}%  ({lo*100:3.0f}-{hi*100:3.0f})  '+'  '.join(f'{Pi[:,c,1].mean()*100:14.0f}%' for Pi in res.values()))
