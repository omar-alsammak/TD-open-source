import pandas as pd
d=pd.read_csv('../../data/final_dataset_clean.csv')
s=d[(d.files_analyzed<150)&(d['loc']<30000)].copy()
s['yr']=pd.to_datetime(s.first_release_date).dt.year
s=s.sort_values('yr').head(45)
s[['full_name','language','yr','files_analyzed','loc']].to_csv('results/sample_45.csv',index=False)
print(s[['full_name','language','yr','files_analyzed','loc']].to_string())
