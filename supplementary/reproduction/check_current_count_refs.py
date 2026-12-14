"""Read-only current-source reference and electron-sector count validation."""
from pathlib import Path
import sys, re, json, hashlib
from collections import Counter
import numpy as np
sys.dont_write_bytecode = True
root = Path(__file__).resolve().parents[2]
src = root / 'paper'
codes = root / 'code/figure-reproduction/Codes'
sys.path.insert(0, str(codes))
import step4_lk_thermal as lk
p = lk.THEORY_PARAMS
out = {}
grids = 1 / np.linspace(10,100,900)
max_energy_error = 0
max_density_error = 0
zero_selections = Counter()
for B in grids:
    n = np.arange(1, int(np.floor(p.Lambda**2/(2*B)))+1)
    ep1, _ = lk.landau_level_energies_LL(B,n,p.a,p.c,p.E0)
    ep2, _ = lk.landau_level_energies_LLTR(B,n,p.a,p.c,p.E0)
    zero = np.array([p.E0+p.a*B,p.E0+p.c**2/p.a])
    selected = zero[zero>lk.E_ref_B(B,p)]
    zero_selections[len(selected)] += 1
    explicit = np.sort(np.concatenate([selected,ep1,ep2]))
    actual = lk.carrier_sector_at_B(.01,float(B),p)['energies']
    assert len(explicit)==len(actual)
    max_energy_error = max(max_energy_error,float(np.max(np.abs(explicit-actual))))
    for T in np.geomspace(2e-4,4e-3,8):
        for rho in [.01,.02]:
            mu = lk.solve_mu_for_sector(rho,float(B),float(T),actual)
            density = B/(2*np.pi)*np.sum(lk._fermi((explicit-mu)/T))
            max_density_error=max(max_density_error,abs(density-rho))
assert max_energy_error<1e-14
assert max_density_error<1e-10
out['D13'] = dict(grid_points=900, temperatures=8, densities=[.01,.02], max_energy_error=max_energy_error,max_density_residual=max_density_error,zero_mode_selection_counts=dict(zero_selections),note='Matches strict > E_ref production code on actual sampled fields; no assertion about arbitrary parameter sets or the exactly degenerate boundary.')
sources = {}
labels = {}
for name in ['manuscript','appendix']:
    path=src/(name+'.tex')
    raw=path.read_text(encoding='utf-8')
    text=re.sub(r'(?<!\\)%[^\n]*','',raw)
    sources[name]=text
    labels[name]=re.findall(r'\\label\{([^}]+)\}',text)
    out[name]={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'duplicate_labels':[k for k,v in Counter(labels[name]).items() if v>1]}
for name,text in sources.items():
    valid=set(labels[name])
    if name=='appendix': valid.update(labels['manuscript'])
    else: valid.update('SM-'+x for x in labels['appendix'])
    refs=re.findall(r'\\(?:eqref|ref|pageref)\{([^}]+)\}',text)
    missing=sorted(set(refs)-valid-{'#1'})
    out[name]['reference_count']=len(refs)
    out[name]['missing_source_labels']=missing
    assert not missing
    assert not out[name]['duplicate_labels']
dest=Path(__file__).resolve().parent/'check_current_count_refs.json'
dest.write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(out,indent=2))
