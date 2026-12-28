import os,re,subprocess,pandas as pd
full=pd.read_csv('../../data/final_dataset_clean.csv').set_index('full_name')
def sh(cmd,cwd=None,t=300):
    return subprocess.run(cmd,shell=True,cwd=cwd,capture_output=True,text=True,timeout=t)
def is_test(path):
    p=path.lower(); parts=p.split('/'); fn=parts[-1]
    return any(x in ('test','tests','testing','androidtest','unittest') for x in parts[:-1]) or fn.startswith('test_') or fn.endswith('_test.py') or re.search(r'(test|tests|it)\.java$',fn) is not None or fn=='conftest.py' or fn.startswith('test')
sel=['brettwooldridge/HikariCP','cookiecutter/cookiecutter','daimajia/AndroidViewAnimations','android10/Android-CleanArchitecture','nostra13/Android-Universal-Image-Loader','zhihu/Matisse','tqdm/tqdm','plotly/dash','alibaba/ARouter','JakeWharton/butterknife','greenrobot/EventBus','Z4nzu/hackingtool','jhao104/proxy_pool','tornadoweb/tornado','facebook/prophet','google/gson','xuxueli/xxl-job','magic-wormhole/magic-wormhole']
rows=[]
for r in sel:
    root='clones/'+r.replace('/','_'); lang=full.loc[r,'language']; ext='.java' if lang=='Java' else '.py'
    sh("git fetch -q --depth=1 origin 'refs/tags/*:refs/tags/*'",cwd=root)
    fe=sh("git for-each-ref --format='%(creatordate:short)|%(refname:short)' refs/tags",cwd=root).stdout.strip().split('\n')
    fe=sorted([x.split('|') for x in fe if x and not x.startswith('|')])
    fe=[x for x in fe if x[0]>'1999']
    if not fe: rows.append((r,'no tags')); continue
    d0,tag=fe[0]
    sh('git checkout -q -f '+tag,cwd=root)
    files=[]
    for dp,dn,fn in os.walk(root):
        if '/.git' in dp+'/': continue
        for f in fn:
            if f.endswith(ext):
                rel=os.path.join(dp,f)[len(root)+1:]
                if not is_test(rel): files.append(rel)
    tot=0
    for f in files:
        try: tot+=len(open(os.path.join(root,f),encoding='utf8',errors='ignore').read().splitlines())
        except: pass
    rows.append((r,tag,d0,full.loc[r,'first_release_date'],int(full.loc[r,'files_analyzed']),len(files),int(full.loc[r,'loc']),tot))
T=pd.DataFrame([x for x in rows if len(x)>2],columns=['repo','earliest_tag','tag_date','dataset_first_release','files_dataset','files_at_first_tag','loc_dataset','loc_at_first_tag'])
C=pd.read_csv('results/head_counts.csv').set_index('repo')
T['files_at_HEAD']=T.repo.map(C.nt_f); T['loc_at_HEAD']=T.repo.map(C.nt_l)
pd.set_option('display.width',250); print(T.to_string()); T.to_csv('results/first_tag_vs_head.csv',index=False)
