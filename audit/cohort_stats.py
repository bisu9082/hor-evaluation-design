"""Every cohort figure the manuscript body states, computed from the feature bundle and the M2OR
source tables and written to cohort_stats.json, so that audit27 can trace the body to a record.
Values that the claims document already carries are asserted to agree here rather than restated."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np, pandas as pd, json, os, re, io

Z=np.load(_R+'/rebuild/pcmrf_bundle_v3.npz',allow_pickle=True)
d=pd.DataFrame({'rid':Z['rid'],'cid':Z['cid'],'off':Z['y_off'],'on':Z['y_on']})
o={}

# records, combinations and the repeats among them
o['records']=len(d)
combos=d.groupby(['rid','cid']).size()
o['distinct_combinations']=int(len(combos))
dup=combos[combos>1]
o['repeated_combinations']=int(len(dup))
o['records_in_repeats']=int(dup.sum())
o['receptors_in_repeats']=int(dup.reset_index().rid.nunique())
sub=d.merge(dup.rename('n').reset_index(),on=['rid','cid'])
o['repeat_label_disagreements']=int((sub.groupby(['rid','cid']).off.nunique()>1).sum()
                                   +(sub.groupby(['rid','cid'])['on'].nunique()>1).sum())
o['positives_in_repeats_off']=int(sub.off.sum()); o['positives_in_repeats_on']=int(sub['on'].sum())

# the assay stage of each repeated record, from the M2OR source table
RAW='/mnt/user-data/uploads/biglongold/data/m2or/pairs.csv'
if os.path.exists(RAW):
    p=pd.read_csv(RAW,sep=';')
    r=int(dup.reset_index().rid.iloc[0])
    s=p[(p.main_receptors_id==r)&(p.main_compounds_id.isin(dup.reset_index().cid))]
    pat=s.groupby('main_compounds_id').data_quality.apply(lambda x:' + '.join(sorted(x))).value_counts()
    o['repeats_primary_plus_secondary']=int(pat.get('primaryScreening + secondaryScreening',0))
    o['repeats_two_secondary']=int(pat.get('secondaryScreening + secondaryScreening',0))
    o['repeat_records_all_non_responsive']=bool(set(s.responsive.unique())=={0})

# entities and labels
o['receptors']=int(d.rid.nunique()); o['odorants']=int(d.cid.nunique())
o['positives_off']=int(d.off.sum()); o['positives_on']=int(d['on'].sum())
o['positives_added_by_on']=o['positives_on']-o['positives_off']
o['prevalence_off']=round(o['positives_off']/len(d),3); o['prevalence_on']=round(o['positives_on']/len(d),3)

# degree structure of the two axes
pr=d.groupby('rid').size(); pc=d.groupby('cid').size(); uc=d.groupby('cid').rid.nunique()
o['median_pairs_per_receptor']=int(pr.median()); o['median_pairs_per_odorant']=int(pc.median())
o['odorant_degree_min']=int(pc.min()); o['odorant_degree_max']=int(pc.max())
hi=uc[uc>=100]
o['panel_odorants']=int(len(hi)); o['panel_odorant_min_receptors']=int(hi.min())
o['panel_share_percent']=int(round(100*d.cid.isin(hi.index).mean()))
o['other_odorants']=int(len(uc)-len(hi)); o['other_odorant_max_receptors']=int(uc[uc<100].max())

json.dump(o,open(_R+'/audit/cohort_stats.json','w'),indent=1)

# anything the claims document already states must agree with what was just computed
C=io.open(_R+'/proto25/claims_v25.tex',encoding='utf-8').read().replace('{,}','').replace(',','')
lits={float(x) for x in re.findall(r'(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w])',C)}
CARRIED=('records','receptors','odorants','positives_off','positives_added_by_on')
shared=[k for k in CARRIED if float(o[k]) in lits]
missing=[k for k in CARRIED if float(o[k]) not in lits]
assert not missing, 'claims no longer carries these cohort values: %s'%missing
# noted, not asserted: the claims document states no prevalence for either label, so the two
# prevalences in the manuscript rest on this record alone.
absent=[k for k in ('prevalence_off','prevalence_on') if float(o[k]) not in lits]
if absent: print('  note: claims carries no prevalence; the manuscript rests on this record for %s'%absent)
for k,v in sorted(o.items()): print('  %-34s %s'%(k,v))
print('\nagrees with the claims document on %d shared values'%len(shared))
