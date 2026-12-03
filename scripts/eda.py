"""Stage 2 descriptive EDA on all records. No fitting, split or feature selection."""
from pathlib import Path
import sys,os,json
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/ida_final_mpl')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from scipy.stats import chi2_contingency
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from src.preprocessing import load_data,schema
X,y,groups,ids=load_data();O=R/'results/eda';F=R/'figures/eda';O.mkdir(exist_ok=True,parents=True);F.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.labelcolor':'#203447','text.color':'#203447','savefig.dpi':180})
colors=['#237f96','#d26442'];names=['Legitimate','Phishing'];rows=[];effect=[]
for spec in schema():
 c=spec['attribute'];codes=spec['allowed_codes'];probs=[]
 for cls in [0,1]:
  p=[]
  for code in codes:
   count=int(((X[c]==code)&(y==cls)).sum());den=int((y==cls).sum());p.append(count/den)
   rows.append(dict(attribute=c,code=code,is_phishing=cls,count=count,class_total=den,within_class_proportion=count/den))
  probs.append(np.array(p))
 effect.append(dict(attribute=c,total_variation=float(abs(probs[0]-probs[1]).sum()/2)))
freq=pd.DataFrame(rows);freq.to_csv(O/'class_conditional_frequencies.csv',index=False)
effects=pd.DataFrame(effect).sort_values('total_variation',ascending=False);effects.to_csv(O/'distribution_separation.csv',index=False)
# All 30 features, each block normalised within a class; blank means undeclared code.
heat=np.full((30,6),np.nan)
for i,c in enumerate(X.columns):
 for cls in [0,1]:
  for code in [-1,0,1]:
   v=freq[(freq.attribute==c)&(freq.is_phishing==cls)&(freq.code==code)]
   if len(v):heat[i,cls*3+code+1]=100*v.within_class_proportion.iloc[0]
fig,ax=plt.subplots(figsize=(9,11));im=ax.imshow(np.ma.masked_invalid(heat),vmin=0,vmax=100,cmap='Blues',aspect='auto')
ax.set(yticks=range(30),yticklabels=X.columns,xticks=range(6),xticklabels=['L: −1','L: 0','L: +1','P: −1','P: 0','P: +1'],title='Every attribute: category frequencies within each class')
ax.axvline(2.5,color='white',lw=3)
for i in range(30):
 for j in range(6):
  if np.isfinite(heat[i,j]):ax.text(j,i,f'{heat[i,j]:.0f}',ha='center',va='center',fontsize=8,color='white' if heat[i,j]>60 else '#203447')
fig.colorbar(im,ax=ax,label='Within-class percentage',shrink=.5);fig.text(.42,.015,'L = legitimate; P = phishing. Blank cells = code not in the source schema.',ha='center',fontsize=9);fig.tight_layout(rect=(0,.03,1,1));fig.savefig(F/'all_attribute_distributions.png');plt.close(fig)
fig,axes=plt.subplots(2,3,figsize=(11,6),sharey=True)
for ax,c in zip(axes.flat,effects.attribute.head(6)):
 codes=next(s['allowed_codes'] for s in schema() if s['attribute']==c)
 for cls in [0,1]:
  q=freq[(freq.attribute==c)&(freq.is_phishing==cls)].set_index('code').loc[codes]
  ax.bar(np.arange(len(codes))+(cls-.5)*.36,q.within_class_proportion*100,width=.36,color=colors[cls],label=names[cls])
 ax.set(title=c,xlabel='Original category code',xticks=range(len(codes)),xticklabels=codes,ylim=(0,105));ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
for ax in axes[:,0]:ax.set_ylabel('Within-class percentage')
axes[0,0].legend(frameon=False,fontsize=8);fig.suptitle('Six largest descriptive class-distribution differences',fontsize=14);fig.tight_layout();fig.savefig(F/'key_attribute_distributions.png');plt.close(fig)
# Cramer's V treats codes as categorical; no ordinal spacing assumption.
pairs=[]
for i,a in enumerate(X.columns):
 for b in X.columns[i+1:]:
  tab=pd.crosstab(X[a],X[b]);chi=chi2_contingency(tab,correction=False)[0]
  v=np.sqrt(chi/(len(X)*min(tab.shape[0]-1,tab.shape[1]-1)))
  pairs.append(dict(attribute_a=a,attribute_b=b,cramers_v=float(v)))
pairs=pd.DataFrame(pairs).sort_values('cramers_v',ascending=False);pairs.to_csv(O/'predictor_associations.csv',index=False)
q=pairs.head(8).iloc[::-1];fig,ax=plt.subplots(figsize=(10,4));ax.barh([f'{a} / {b}' for a,b in zip(q.attribute_a,q.attribute_b)],q.cramers_v,color=colors[0]);ax.set(xlim=(0,1.08),xlabel="Cramér's V (0 to 1)",title='Strongest categorical associations between predictors')
for i,v in enumerate(q.cramers_v):ax.text(v+.01,i,f'{v:.3f}',va='center')
fig.tight_layout();fig.savefig(F/'predictor_associations.png');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(9,3.2));counts=y.value_counts().reindex([0,1])
axes[0].bar(names,counts,color=colors);axes[0].set(title='Class balance',ylabel='Records',ylim=(0,7200))
for i,n in enumerate(counts):axes[0].text(i,n+120,f'{n:,}\n{n/len(y):.2%}',ha='center')
size=groups.map(groups.value_counts());conflict=pd.DataFrame({'g':groups,'y':y}).groupby('g').y.nunique();bad=groups.map(conflict)>1
n=[int((size==1).sum()),int(((size>1)&~bad).sum()),int(bad.sum())]
axes[1].bar(['Unique vector','Repeated vector\nsame label','Conflicting\nlabels'],n,color=['#237f96','#665d9c','#d26442']);axes[1].set(title='Feature overlap: all records retained',ylabel='Records',ylim=(0,9000))
for i,count in enumerate(n):axes[1].text(i,count+120,f'{count:,}',ha='center')
fig.tight_layout();fig.savefig(F/'data_overview.png');plt.close(fig)
summary={'scope':'Full dataset descriptive EDA; not held-out evaluation or feature selection','class_counts':{names[i]:int(counts.iloc[i]) for i in [0,1]},'record_overlap_counts':dict(zip(['unique_vectors','repeated_same_label','conflicting_labels'],n)),'largest_distribution_differences':effects.head(6).to_dict('records'),'strongest_predictor_associations':pairs.head(8).to_dict('records'),'retained_predictors':list(X.columns),'one_hot_columns':sum(len(s['allowed_codes']) for s in schema()),'preprocessing':'All predictors retained; one-hot categories from ARFF; no imputation, scaling, balancing or engineered features; fit inside training folds','versions':{'matplotlib':matplotlib.__version__}}
(O/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

# Keep LaTeX assets inside its project boundary for sandboxed compilers.
import shutil
report_images=R/"report/images/eda";report_images.mkdir(parents=True,exist_ok=True)
for filename in ["data_overview.png","key_attribute_distributions.png","predictor_associations.png"]:
    shutil.copy2(F/filename,report_images/filename)
