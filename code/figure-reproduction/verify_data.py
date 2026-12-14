"""Check public CSV relationships and printed paper tables (no numerical rerun).

Run from the repository root: python code/figure-reproduction/verify_data.py
Writes only code/figure-reproduction/generated/data_check.json.
"""
from pathlib import Path
import argparse
import csv
import json
import math
import re


ROOT = Path(__file__).resolve().parents[2]
DATA = Path('figures/appendix_numerics_fresh')


def rows(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-12)


def key(row):
    return (float(row['rho']), row['window'])


def compare_csv(fresh, accepted):
    left, right = rows(fresh), rows(accepted)
    require(len(left) == len(right), f'{fresh.name}: row count differs')
    numeric = 0
    maximum = 0.0
    differences = []
    for i, (a, b) in enumerate(zip(left, right)):
        require(a.keys() == b.keys(), f'{fresh.name}: columns differ')
        for column in a:
            try:
                x, y = float(a[column]), float(b[column])
            except ValueError:
                if a[column] != b[column]:
                    differences.append([i, column, a[column], b[column]])
                continue
            numeric += 1
            if math.isnan(x) and math.isnan(y):
                continue
            maximum = max(maximum, abs(x-y))
            if not close(x, y):
                differences.append([i, column, a[column], b[column]])
    return {'rows': len(left), 'numeric_cells': numeric,
            'maximum_absolute_difference': maximum, 'differences': differences,
            'byte_identical': fresh.read_bytes() == accepted.read_bytes(),
            'pass': not differences}


def verify(root=ROOT):
    windows = rows(root/DATA/'appD3_lambda1_zero_aligned_windows.csv')
    amps = rows(root/DATA/'appD4_lambda1_window_p1_damping.csv')
    fits = rows(root/DATA/'appD4_lambda1_window_p1_fit_summary.csv')
    masses = rows(root/DATA/'appD5_lambda1_effective_mass_summary.csv')
    require((len(windows), len(amps), len(fits), len(masses)) == (18,144,18,18),
            'Unexpected Appendix D data dimensions')
    wi, fi, mi = ({key(r):r for r in rs} for rs in [windows,fits,masses])
    require(len(wi)==len(fi)==len(mi)==18 and wi.keys()==fi.keys()==mi.keys(),
            'Window/fit/mass keys differ or are duplicated')
    checked_relations = 0
    for k, window in wi.items():
        fit, mass = fi[k], mi[k]
        group = sorted((r for r in amps if key(r)==k), key=lambda r:float(r['T']))
        require(len(group)==8 and len({r['T'] for r in group})==8, f'{k}: temperature count')
        require(close(window['Bbar'], 2/(float(window['x_min'])+float(window['x_max']))),
                f'{k}: inverse-field midpoint conversion')
        require(close(window['window_length'], float(window['x_max'])-float(window['x_min'])),
                f'{k}: window length')
        require(close(window['expected_period'], 1/float(window['F_expected'])), f'{k}: period')
        for row in [fit,mass]+group:
            for column in ['x_min','x_max','Bbar','F_expected','active_density']:
                require(close(row[column],window[column]),f'{k}: {column} differs across files')
                checked_relations += 1
        for row in [mass]+group:
            require(close(row['m_eff_fit'],fit['m_eff_fit']), f'{k}: fitted mass differs')
            checked_relations += 1
        require(close(fit['amp0'],group[0]['p1_amplitude']),f'{k}: reference amplitude')
        for row in group:
            amplitude=math.hypot(float(row['cos_coeff']),float(row['sin_coeff']))
            require(close(row['p1_amplitude'],amplitude),f'{k}: projected amplitude')
            require(close(row['p1_amplitude_norm'],amplitude/float(fit['amp0'])),f'{k}: normalization')
            checked_relations += 2

    tex=(root/'paper/appendix.tex').read_text(encoding='utf-8')
    wblock=tex.split(r'\label{tab:local-window-periods}',1)[1].split(r'\end{table}',1)[0]
    mblock=tex.split(r'\label{tab:window-meff-fit-summary}',1)[1].split(r'\end{table}',1)[0]
    endpoint_checks=[]
    mass_checks=[]
    period_checks=[]
    for k,row in wi.items():
        rho,window=k
        line=next(s for s in wblock.splitlines() if f'{rho:+.3f}' in s)
        values=line.split('&')
        observed=[float(x) for x in re.findall(r'[-+]?\d+\.\d+',values[int(window[1])+1])]
        expected=[round(float(row['x_min']),3),round(float(row['x_max']),3)]
        require(observed==expected,f'{k}: printed window endpoints')
        endpoint_checks.append({'rho':rho,'window':window,'values':expected})
    for rho in sorted({k[0] for k in wi}):
        group=[r for r in windows if float(r['rho'])==rho]
        values=next(s for s in wblock.splitlines() if f'{rho:+.3f}' in s).split('&')
        period=float(group[0]['expected_period'])
        ratio=sum(float(r['window_length']) for r in group)/(3*period)
        observed=[float(re.search(r'\d+\.\d+',values[i]).group()) for i in [4,5]]
        require(observed==[round(period,3),round(ratio,3)],f'{rho}: printed period/span')
        period_checks.append({'rho':rho,'period':period,'span_ratio':ratio})
    for k,row in mi.items():
        rho,window=k
        cell=next(s for s in mblock.splitlines() if f'{rho:+.3f}' in s).split('&')[int(window[1])+2]
        if row['plotted']=='False':
            require('--' in cell,f'{k}: excluded point printed as mass')
            mass_checks.append({'rho':rho,'window':window,'omitted_correctly':True})
            continue
        raw=re.search(r'([-+]?\d+\.\d+)',cell).group(1)
        factor=1e-4 if r'\times10^{-4}' in cell else 1.0
        require(round(float(row['m_eff_fit'])/factor,len(raw.split('.')[1]))==float(raw),
                f'{k}: printed mass precision')
        mass_checks.append({'rho':rho,'window':window,'mass':float(row['m_eff_fit']),
                            'printed_mass':float(raw)*factor})
    main=(root/'paper/manuscript.tex').read_text(encoding='utf-8')
    groups=re.findall(r'\\meff\\approx\(([^)]*)\)',main)
    require(len(groups)==2,'Expected two main-text mass triples')
    main_checks=[]
    for rho,group in zip([0.01,-0.15],groups):
        numbers=re.findall(r'\d+\.\d+',group)
        require(len(numbers)==3,'Expected three masses in main-text tuple')
        for i,printed in enumerate(numbers):
            value=float(mi[(rho,f'W{i}')]['m_eff_fit'])
            require(round(value,len(printed.split('.')[1]))==float(printed),f'{rho}/W{i}: main-text mass')
            main_checks.append({'rho':rho,'window':f'W{i}','mass':value,'printed_mass':float(printed)})
    return {'status':'passed','scope':'cached CSV consistency and paper values; not a fresh simulation',
            'crossrelations_checked':checked_relations,'window_table':endpoint_checks,
            'period_table':period_checks,'mass_table':mass_checks,'main_text_masses':main_checks}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT,help='Publication repository root')
    args=parser.parse_args()
    output=args.root/'code/figure-reproduction/generated'
    output.mkdir(parents=True,exist_ok=True)
    try:
        result=verify(args.root)
    except Exception as exc:
        result={'status':'failed','error':str(exc).replace(str(args.root),'<repo>')}
    (output/'data_check.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(f"Data check: {result['status']}; code/figure-reproduction/generated/data_check.json")
    return 0 if result['status']=='passed' else 1


if __name__=='__main__':
    raise SystemExit(main())
