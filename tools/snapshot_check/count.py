import os,re,pandas as pd
P=pd.read_csv('results/sample_45.csv'); rows=[]
def is_test(path):
    p=path.lower().replace('\\','/'); parts=p.split('/'); fn=parts[-1]
    return any(x in ('test','tests','testing','androidtest','unittest') for x in parts[:-1]) or fn.startswith('test_') or fn.endswith('_test.py') or re.search(r'(test|tests|it)\.java$',fn) is not None or fn=='conftest.py' or fn.startswith('test')
def is_gen(path):
    p=path.lower(); return any(k in p for k in ('generated','/build/','/target/','node_modules','/gen/','_pb2','.min.'))
for _,r in P.iterrows():
    n=r.full_name.replace('/','_'); root='clones/'+n; ext='.java' if r.language=='Java' else '.py'
    allf=[]
    for dp,dn,fn in os.walk(root):
        if '/.git' in dp+'/' : continue
        for f in fn:
            if f.endswith(ext): allf.append(os.path.join(dp,f)[len(root)+1:])
    def cnt(fs):
        tot=0;nb=0
        for f in fs:
            try:
                L=open(os.path.join(root,f),encoding='utf8',errors='ignore').read().splitlines()
            except: continue
            tot+=len(L); nb+=sum(1 for l in L if l.strip())
        return len(fs),tot,nb
    A=cnt(allf); B=cnt([f for f in allf if not is_test(f)]); C=cnt([f for f in allf if not is_test(f) and not is_gen(f)])
    rows.append(dict(repo=r.full_name,lang=r.language,yr=r.yr,files=r.files_analyzed,loc=r['loc'],all_f=A[0],all_l=A[1],nt_f=B[0],nt_l=B[1],nt_nb=B[2],ntg_f=C[0],ntg_l=C[1],ntg_nb=C[2]))
D=pd.DataFrame(rows); D.to_csv('results/head_counts.csv',index=False)
pd.set_option('display.width',250)
print(D[['repo','yr','files','nt_f','ntg_f','all_f','loc','nt_l','nt_nb','ntg_nb']].to_string())
for c in ['all_f','nt_f','ntg_f']: print(c,'exact file-count matches:',(D[c]==D.files).sum(),'/',len(D))
for c in ['all_l','nt_l','nt_nb','ntg_l','ntg_nb']: print(c,'exact loc matches:',(D[c]==D['loc']).sum())
import numpy as np
for c in ['nt_f','ntg_f']:
    print(c,'median ratio to files_analyzed',np.median(D[c]/D.files).round(3))
