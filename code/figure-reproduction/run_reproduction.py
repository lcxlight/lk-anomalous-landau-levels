"""Reproduce figures in generated/repo without replacing accepted artifacts.

Default: main and appendix figures. --main or --appendix restricts the run.
Optional PDF vector checking requires PyMuPDF in this Python environment or
in an interpreter supplied via --pdf-python. See --help for options.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import shutil
import subprocess
import sys
import time

from verify_data import compare_csv, verify

ROOT=Path(__file__).resolve().parents[2]
APPENDIX=['slide12_gap_b2_scaling','make_appendix_figD1_lambda1_deltaOmega_M',
          'make_appendix_figD2_lambda1_magnetization_fft',
          'make_appendix_figD3_lambda1_zero_aligned_windows',
          'make_appendix_figD4_lambda1_window_damping',
          'make_appendix_figD5_lambda1_effective_mass',
          'make_electron_mu_splitting_comparison']
DATA=Path('figures/appendix_numerics_fresh')
DENSE=Path('figures/spin_counting_diagnostics/electron_LL_near_fermi_summary_dense_public.csv')


def long_path(path):
    path=path.resolve()
    if os.name=='nt' and not str(path).startswith('\\\\?\\'):
        path=Path('\\\\?\\'+str(path))
    return path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sanitize(text, root, scratch):
    for path,label in [(scratch,'<generated-repo>'),(root,'<repo>')]:
        text=text.replace(str(path),label)
        text=text.replace(str(path).replace('\\\\?\\',''),label)
    return text


def snapshot(root):
    result={}
    for name in ['paper','figures','code/figure-reproduction/Codes']:
        for p in (root/name).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:
                result[p.relative_to(root).as_posix()]=sha(p)
    return result


def worker(repo, module_name):
    repo=long_path(repo)
    sys.path.insert(0,str(repo/'code/figure-reproduction/Codes'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    original=Figure.savefig
    def save(fig,name,*args,**kwargs):
        destination=long_path(Path(name))
        if not destination.is_relative_to(repo):
            raise ValueError('Figure attempted to write outside generated/repo')
        return original(fig,destination,*args,**kwargs)
    Figure.savefig=save
    module=importlib.import_module(module_name)
    module.main()


def dense_check(repo):
    repo=long_path(repo)
    sys.path.insert(0,str(repo/'code/figure-reproduction/Codes'))
    import numpy as np
    from make_appendix_figD1_lambda1_deltaOmega_M import active_sector_for_density
    from step4_lk_thermal import solve_mu_for_sector,sector_filling_finite_T,E_ref_B,THEORY_PARAMS
    with (repo/DENSE).open(newline='',encoding='utf-8') as stream:
        rows=list(csv.DictReader(stream))
    maxima={k:0.0 for k in ['mu','E_ref','below_E','above_E','fermi_bracketing_spacing','density_residual']}
    residual_max=0.0
    for row in rows:
        rho,B,T=[float(row[k]) for k in ['rho','B','T']]
        _,energies,_,target=active_sector_for_density(rho,B)
        mu=solve_mu_for_sector(target,B,T,energies)
        energies=np.sort(energies)
        below=energies[energies<=mu][-1]
        above=energies[energies>mu][0]
        residual=sector_filling_finite_T(mu,B,T,energies)-target
        values={'mu':mu,'E_ref':E_ref_B(B,THEORY_PARAMS),'below_E':below,'above_E':above,
                'fermi_bracketing_spacing':above-below,'density_residual':residual}
        for key,value in values.items():
            maxima[key]=max(maxima[key],abs(value-float(row[key])))
        if len(energies)!=int(row['active_level_count']):
            raise ValueError('Dense diagnostic level count differs')
        residual_max=max(residual_max,abs(residual))
    return {'rows':len(rows),'max_absolute_differences':maxima,'max_density_residual':residual_max,
            'pass':all(v<=1e-10 for v in maxima.values())}


def pdf_check(root, repo, scope='all'):
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz
    def normalize(value):
        if isinstance(value,(fitz.Point,fitz.Rect,fitz.Quad)):
            return [normalize(x) for x in value]
        if isinstance(value,dict):
            return {k:normalize(v) for k,v in value.items()}
        if isinstance(value,(tuple,list)):
            return [normalize(x) for x in value]
        return value
    def numerical_diff(a,b):
        if isinstance(a,(float,int)) and not isinstance(a,bool) and isinstance(b,(float,int)):
            return abs(a-b)
        if type(a)!=type(b): return math.inf
        if isinstance(a,dict):
            return max([0]+[numerical_diff(a[k],b[k]) for k in a]) if a.keys()==b.keys() else math.inf
        if isinstance(a,list):
            return max([0]+[numerical_diff(x,y) for x,y in zip(a,b)]) if len(a)==len(b) else math.inf
        return 0.0 if a==b else math.inf
    def segment_distance(point,start,end):
        dx,dy=end[0]-start[0],end[1]-start[1]
        denom=dx*dx+dy*dy
        t=max(0,min(1,((point[0]-start[0])*dx+(point[1]-start[1])*dy)/denom)) if denom else 0
        return math.hypot(point[0]-start[0]-t*dx,point[1]-start[1]-t*dy)
    def polyline_distance(a,b):
        def segments(items):
            output=[]
            for item in items:
                if item[0]=='l':
                    output.append((tuple(item[1]),tuple(item[2])))
                elif item[0]=='c':
                    # Font outlines can encode equivalent curves with slightly
                    # different Bezier control points. Compare the outlines,
                    # not coordinates of off-curve control points.
                    p0,p1,p2,p3=item[1:]
                    points=[]
                    for j in range(33):
                        t=j/32;u=1-t
                        points.append(tuple(u**3*p0[k]+3*u*u*t*p1[k]+3*u*t*t*p2[k]+t**3*p3[k] for k in [0,1]))
                    output.extend(zip(points[:-1],points[1:]))
                else:
                    return None
            return output
        sa,sb=segments(a),segments(b)
        if not sa or not sb:
            return numerical_diff(normalize(a),normalize(b))
        def directed(left,right):
            points={p for line in left for p in line}
            return max(min(segment_distance(p,x,y) for x,y in right) for p in points)
        return max(directed(sa,sb),directed(sb,sa))
    def drawing_distance(a,b):
        if len(a)!=len(b):return math.inf,math.inf
        maximum=0.0;typography=0.0
        for left,right in zip(a,b):
            if left==right:continue
            # PDF coordinates can contain different nearly-collinear vertices
            # after Matplotlib path simplification. Compare their polylines.
            distance=polyline_distance(left['items'],right['items'])
            # In these figures, filled black outlines are mathtext glyphs.
            # Keep their measured export variation explicit, separate from
            # data/axes geometry; extracted text is still required to match.
            black_outline=all(d['type']=='f' and d['fill']==(0.0,0.0,0.0) and
                              d['color'] is None for d in [left,right])
            if black_outline:typography=max(typography,distance)
            else:maximum=max(maximum,distance)
            la={k:v for k,v in left.items() if k not in ['items','rect']}
            rb={k:v for k,v in right.items() if k not in ['items','rect']}
            maximum=max(maximum,numerical_diff(normalize(la),normalize(rb)))
        return maximum,typography
    checks={}
    for fresh in (repo/'figures').rglob('*.pdf'):
        is_main=fresh.name.startswith('main_fig')
        if (scope=='main' and not is_main) or (scope=='appendix' and is_main):
            continue
        relative=fresh.relative_to(repo)
        accepted=root/relative
        if not accepted.exists():
            checks[relative.as_posix()]={'pass':False,'reason':'Accepted PDF missing'}
            continue
        with fitz.open(fresh) as a,fitz.open(accepted) as b:
            text_equal=[p.get_text() for p in a]==[p.get_text() for p in b]
            distances=[drawing_distance(x.get_drawings(),y.get_drawings()) for x,y in zip(a,b)] if len(a)==len(b) else [(math.inf,math.inf)]
            geometry=max(d[0] for d in distances)
            typography=max(d[1] for d in distances)
        tolerance=0.1 if fresh.name.startswith('main_fig') else 0.0001
        checks[relative.as_posix()]={'text_equal':text_equal,
            'max_vector_geometry_difference':geometry if math.isfinite(geometry) else None,
            'typography_max_difference_pt':typography if math.isfinite(typography) else None,
            'exact_pdf_geometry':geometry==0 and typography==0,
            'rendering_warning':('Filled-black mathtext outlines differ; canonical PDF retained.' if typography>0.0001 else None),
            'tolerance':tolerance,'pass':text_equal and geometry<=tolerance and math.isfinite(typography)}
    png=repo/DATA/'slide12_gap_b2_scaling.png'
    if png.exists() and scope!='main':
        checks[(DATA/png.name).as_posix()]={'byte_identical':png.read_bytes()==(root/DATA/png.name).read_bytes(),
                                          'pass':png.read_bytes()==(root/DATA/png.name).read_bytes()}
    return {'status':'passed' if all(c['pass'] for c in checks.values()) else 'failed','figures':checks}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--main',action='store_true',help='Reproduce only main Figs. 1–4')
    group.add_argument('--appendix',action='store_true',help='Reproduce only Appendix figures and data')
    parser.add_argument('--pdf-python',default=sys.executable,help='Python interpreter with PyMuPDF for PDF verification')
    parser.add_argument('--worker',help=argparse.SUPPRESS)
    parser.add_argument('--repo',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--pdf-check',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:
        if args.worker=='dense':
            result=dense_check(args.repo)
            (args.repo.parent/'dense_check.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        else:
            worker(args.repo,args.worker)
        return 0
    if args.pdf_check:
        result=pdf_check(long_path(ROOT),long_path(args.repo),
                         'main' if args.main else 'appendix' if args.appendix else 'all')
        (args.repo.parent/'figure_check.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        return 0 if result['status']=='passed' else 1
    root=long_path(ROOT)
    generated=root/'code/figure-reproduction/generated'
    repo=generated/'repo'
    generated.mkdir(parents=True,exist_ok=True)
    protected=snapshot(root)
    result={'status':'running','scope':'main' if args.main else 'appendix' if args.appendix else 'all',
            'source_hashes':protected,'runs':[]}
    try:
        result['paper_data_check']=verify(root)
        codes=Path('code/figure-reproduction/Codes')
        (repo/codes).mkdir(parents=True,exist_ok=True)
        for source in (root/codes).glob('*.py'):
            shutil.copyfile(source,repo/codes/source.name)
        (repo/DENSE).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(root/DENSE,repo/DENSE)
        # Main-only generation needs the accepted D3/D4/D5 CSV inputs.
        if args.main:
            (repo/DATA).mkdir(parents=True,exist_ok=True)
            for source in (root/DATA).glob('*.csv'):
                shutil.copyfile(source,repo/DATA/source.name)
        names=[] if args.main else APPENDIX+['dense']
        if not args.appendix:
            names+=['make_manuscript_figures']
        for name in names:
            start=time.monotonic()
            command=[sys.executable,'-B',str(Path(__file__).resolve()),'--worker',name,'--repo',str(repo)]
            process=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',errors='replace')
            (generated/(name+'.log')).write_text(sanitize(process.stdout+process.stderr,root,repo),encoding='utf-8')
            result['runs'].append({'script':name,'exit_code':process.returncode,'seconds':round(time.monotonic()-start,3)})
            print(f'{name}: exit {process.returncode}',flush=True)
            if process.returncode:
                raise RuntimeError(f'{name} failed; see its generated log')
        result['csv_checks']={}
        if not args.main:
            for fresh in (repo/DATA).glob('*.csv'):
                result['csv_checks'][fresh.name]=compare_csv(fresh,root/DATA/fresh.name)
            result['dense_check']=json.loads((generated/'dense_check.json').read_text(encoding='utf-8'))
        (generated/'figure_check.json').unlink(missing_ok=True)
        pdf_command=[args.pdf_python,'-B',str(Path(__file__).resolve()),'--pdf-check','--repo',str(repo)]
        if args.main:pdf_command.append('--main')
        if args.appendix:pdf_command.append('--appendix')
        process=subprocess.run(pdf_command,
                               capture_output=True,text=True,encoding='utf-8',errors='replace')
        (generated/'figure_check.log').write_text(sanitize(process.stdout+process.stderr,root,repo),encoding='utf-8')
        if (generated/'figure_check.json').exists() and process.returncode in [0,1]:
            result['figure_check']=json.loads((generated/'figure_check.json').read_text(encoding='utf-8'))
        else:
            result['figure_check']={'status':'blocked-dependency','reason':'PDF checker unavailable; see figure_check.log'}
        passed=all(c['pass'] for c in result['csv_checks'].values())
        passed=passed and result.get('dense_check',{'pass':True})['pass']
        result['status']='reproduced' if passed and result['figure_check']['status']=='passed' else 'needs-review'
    except Exception as exc:
        result['status']='failed'
        result['error']=sanitize(str(exc),root,repo)
    result['canonical_unchanged']=snapshot(root)==protected
    if not result['canonical_unchanged']:
        result['status']='failed'
    (generated/'reproduction_check.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(f"Result: {result['status']}; code/figure-reproduction/generated/reproduction_check.json")
    return 0 if result['status']=='reproduced' else 1


if __name__=='__main__':
    raise SystemExit(main())
