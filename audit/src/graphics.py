"""Vector charts. All panels are computed directly from the released results."""
from io import BytesIO
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd
import numpy as np

A=Path("audit")
G=A/"figures"
C="#00786E"
B="#16466C"
O="#C34E26"
K="#122F41"
L="#BAD4DA"
F="#EDF5F4"
S="#355767"
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":K,"axes.labelcolor":S,
                     "xtick.color":S,"ytick.color":K,"axes.spines.top":False,"axes.spines.bottom":False,
                     "axes.spines.left":False,"axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"path",
                     "svg.hashsalt":"goat-audit-v1","axes.unicode_minus":True,"xtick.major.size":0,"ytick.major.size":0})
FIGS={}
SPECIES=["Cow/cattle","Goat","Horse","Pig","Przewalski's horse","Sheep","Wild boar"]
SHORT=["Cattle","Goat","Horse","Pig","Przewalski’s","Sheep","Wild boar"]
def read(file):
    return pd.read_csv(A/'tables'/(file+'.csv'))


def series(d,extra=None):
    return d.set_index('task').loc[SPECIES+([extra] if extra else [])]


def start(title,margin=.215):
    f=plt.figure(figsize=(8.1,3.05))
    a=f.add_axes([margin,.205,.964-margin,.625])
    f.text(.007,.933,title,fontsize=12,weight='bold',va="center")
    a.tick_params(axis="both",labelsize=9.4,pad=5)
    a.set_axisbelow(True)
    return a


def close(a,tag,xlabel,guide=True):
    f=a.figure
    if guide:
        a.grid(axis="x",color="#DBE8E9",linewidth=.7)
        a.xaxis.set_major_locator(MaxNLocator(nbins=7))
    a.set_xlabel(xlabel,fontsize=9.5,labelpad=6)
    if a.get_legend_handles_labels()[1]:
        f.legend(*a.get_legend_handles_labels(),loc="upper right",ncol=3,bbox_to_anchor=(.995,.999),
                 fontsize=9,handletextpad=.4,columnspacing=1.1,frameon=False)
    f.canvas.draw()
    rend=f.canvas.get_renderer()
    if f.legends:
        assert f.texts[0].get_window_extent(rend).x1+4 < f.legends[0].get_window_extent(rend).x0,tag
    for item in [*a.get_xticklabels(),*a.get_yticklabels(),a.xaxis.label,*f.texts]:
        if item in a.get_xticklabels() and not a.get_xlim()[0]<=item.get_position()[0]<=a.get_xlim()[1]:
            continue
        if item.get_text() and item.get_visible():
            z=item.get_window_extent(rend)
            assert z.x0>=-1 and z.x1<=f.bbox.x1+2 and z.y0>=-1 and z.y1<f.bbox.y1+1,(tag,item,z)
    f.savefig(G/(tag+".svg"),metadata={"Date":None})
    buf=BytesIO()
    f.savefig(buf,format="pdf",metadata={"CreationDate":None})
    FIGS[tag]=(f.texts[0].get_text(),buf.getvalue())
    plt.close(f)


def layout(a,labels):
    a.set_yticks(np.arange(len(labels)),labels)
    a.set_ylim(len(labels)-.46,-.54)
    for j in range(1,len(labels),2):
        a.axhspan(j-.48,j+.48,color="#F3F8F8",zorder=-1)


def pair(tag,title,names,x1,x2,lab1,lab2,units,ref=None,margin=.215):
    a=start(title,margin)
    layout(a,names)
    y=np.arange(len(names))
    a.hlines(y,x1,x2,color=L,lw=2.8)
    if ref is not None:
        a.axvline(ref,ls="--",lw=1,color=S)
    a.scatter(x1,y,c=O,s=36,marker="o",label=lab1,zorder=3)
    a.scatter(x2,y,c=C,s=32,marker="D",label=lab2,zorder=4,edgecolors="white",lw=.45)
    a.margins(x=.08)
    close(a,tag,units)


def bars(tag,title,names,values,units,prec=1,margin=.215):
    a=start(title,margin)
    layout(a,names)
    vals=np.asarray(values)
    a.barh(range(len(vals)),vals,color=[C if v>=0 else O for v in vals],height=.56)
    a.axvline(0,color=K,lw=.6)
    span=max(vals.max(),0)-min(vals.min(),0)
    for i,v in enumerate(vals):
        a.text(v+(.012 if v>=0 else -.012)*span,i,f"{v:.{prec}f}",ha="left" if v>=0 else "right",va="center",fontsize=9)
    a.set_xlim(min(vals.min()*1.24,0),max(vals.max()*1.19,0))
    close(a,tag,units)


def ci(tag,title,names,m,lo,hi,units,margin=.215):
    a=start(title,margin)
    layout(a,names)
    yy=np.arange(len(names))
    a.axvline(0,color=K,ls='--',lw=1)
    a.hlines(yy,lo,hi,lw=2.7,color=L)
    a.scatter(m,yy,color=C,marker="D",s=28,zorder=3)
    close(a,tag,units)


def render():
    G.mkdir(exist_ok=True)
    z=series(read("19_rank_summary"),"UK paired")
    bars("19a","How often did the selected model change?",SHORT+["UK contexts"],z.distinct,"Changed choices in 12 paired decisions per task",0)
    pair("19b","Earlier two-model comparison",SHORT,100*series(read("19_legacy_reversals").query("weight=='call'")).file_lead,
         100*series(read("19_legacy_reversals").query("weight=='call'")).strict_lead,
         "File split","Animal split","ExtraTrees minus logistic regression in macro F1 points, weighted by call",0)
    if (A/'tables/20_draws.csv').exists():
        s=read("20_summary")
        z=s[s.metric=="Brier"].sort_values(["model","map"])
        ci("20a","Familiar sources and prediction error",[f"{m}   {i}" for m,i in zip(z.model,z['map'])],z['mean'],z.q025,z.q975,
           "Brier reduction with a familiar source    /    mean and central 95% of allocations")
        e=read("26_local").groupby(["context","model"])[["own_tv","other_tv"]].mean()
        local=e.xs('Forest',level=1)
        names=['Feeding','Heat','Injury or death','Reunion','Separation','Parturition','Visitors','Social isolation']
        pair("20b","Changes after a one-pair swap",names,local.own_tv,local.other_tv,"Swapped pair","Other groups",
             "Mean total variation of predicted probabilities in the same context, random forest")
    q=read("21_support").query("task!='UK contexts'")
    a=start("How many animals support a paired test?",.21)
    layout(a,SHORT)
    for col,cut,label in [(L,0,"All"),(B,1,"Paired"),(C,2,"Two each")]:
        vals=q[q.minimum>=cut].groupby("task").size().loc[SPECIES]
        a.barh(range(7),vals,color=col,height=.59,label=label)
    close(a,"21a","Animal count    /    paired requires both labels, two each requires at least two per label")
    z=series(read("21_familiarity"),"UK contexts")
    pair("21b","Effect of caller familiarity",SHORT+["UK contexts"],z.empirical_gain,z.balanced_gain,
         "Observed","Balanced","Brier loss on unseen minus familiar callers    /    positive favours familiar",0)
    z=read('22_influence')
    u=z[z.omit==99030]
    names=['Original','Match full','Match reduced','C = 0.1','C = 1','C = 10','Equal calls','Trees, balanced','Trees, equal calls']
    pair("22a","Removing goat 99030",names,u.loss_ba*100,u.loss_auc*100,"Balanced accuracy","AUC",
         "Score before minus score after removal, in percentage points",0,margin=.244)
    s=z[z.setting=="fixed_C1"].sort_values("loss_ba",ascending=False)
    bars("22b","Which goat changes performance most?",s.omit.astype(str),s.loss_ba*100,
         "Loss in balanced accuracy, points    /    logistic regression, total weight 100",margin=.15)
    t=read("23_ranges").query("donor=='all'")
    a=start("Range across all retained cohorts",.11)
    x=t.removed.to_numpy()
    a.fill_between(x,100*t.ba_min,100*t.ba_max,color="#DBE9EE",label="Range")
    a.fill_between(x,100*t.ba_q25,100*t.ba_q75,color="#86C9BC",label="Middle half")
    a.plot(x,100*t.ba_median,"o-",color=B,lw=2,label="Median",ms=5)
    a.axhline(50,color=O,ls="--")
    a.set_xticks(x)
    a.set_ylabel("Balanced accuracy (%)",fontsize=9)
    a.grid(axis="y",alpha=.2)
    close(a,"23a","Number of goats removed from the original ten",False)
    z=read("23_subsets").query("removed>0")
    a=start("How much did cohort composition matter?",.115)
    for hit,c,label in [(0,C,"Retained"),(1,O,"Excluded")]:
        data=[z[(z.removed==n)&(z.excludes_99030==hit)].refit_ba.to_numpy()*100 for n in range(1,6)]
        a.boxplot(data,positions=np.arange(1,6)+(.16 if hit else -.16),widths=.25,patch_artist=True,
                  boxprops={"facecolor":c,"edgecolor":c},medianprops={"color":"white","linewidth":1.5},
                  whiskerprops={"color":c},capprops={'color':c},flierprops={'markersize':3,'markeredgecolor':c})
        a.scatter([],[],label=label,color=c)
    a.set_xticks(range(1,6),['1','2','3','4','5'])
    a.axhline(50,ls="--",color=S,lw=1)
    a.set_ylabel("Balanced accuracy (%)",fontsize=9)
    close(a,"23b","Goats removed    /    cohorts separated by whether goat 99030 remained",False)
    d=read("24_budget")
    z=series(d.query("calls==4"),"UK contexts")
    pair("24a","Four calls, different animal counts",SHORT+["UK contexts"],100*z.depth_ba,100*z.breadth_ba,"One animal","Two animals","Mean balanced accuracy (%) on the same unseen callers",50)
    a=start("All feasible fixed-budget comparisons",.124)
    for isuk,color,label in [(False,B,"Valence"),(True,O,"UK contexts")]:
        use=d[d.task.eq('UK contexts')==isuk]
        a.scatter(use.calls,use.difference_ba*100,s=28,color=color,edgecolors="white",lw=.5,alpha=.85,label=label)
    a.set_xscale("log",base=2)
    ticks=np.sort(d.calls.unique())
    a.set_xticks(ticks,ticks.astype(str),fontsize=8)
    a.axhline(0,color=S,ls='--',lw=1)
    a.set_ylabel("Change in points",fontsize=9)
    close(a,"24b","Training calls    /    balanced accuracy after doubling the animal count minus baseline",False)
    for tag,feat,label in [("25a","active_s","Active duration"),("25b","centroid_hz","Spectral centroid")]:
        z=series(read("25_contrasts").query("feature==@feat"),"UK isolation")
        pair(tag,label,SHORT+['UK contexts'],z.pooled_ratio,z.reml_ratio,"Pooled calls","Mixed model",
             "Geometric ratio    /    positive to negative valence, or UK isolation to frustration",1)
    d=read("26_controls").query("weight=='call' and archive=='Italy'")
    z=d.pivot(index="control",columns="split",values="macro_f1")
    which=['Filename','Suffix','Group ID','Blinded','Duration','Amplitude','Audio']
    pair("26a","Which input predicts the label?",which,z.loc[which,'file']*100,z.loc[which,'group']*100,
         "File split","Group split","Italian context classification, call-weighted macro F1 (%)")
    vals=z.loc[['Drop '+x for x in ["0-500","500-1500","1500-4000","4000-8000"]],'group']
    bars("26b","Information in four spectral bands",["0–500","500–1,500","1,500–4,000","4,000–8,000"],
         (z.loc['All bands','group']-vals)*100,"Loss in macro F1 points when each band’s features are removed    /    band in Hz",2)
    t=read("27_paired").query("metric=='f1'")
    ci("27a","Retraining changes the uncertainty",["Valence, refit","Valence, fixed","Contexts, refit","Contexts, fixed"],
       100*t['median'],100*t.lo,100*t.hi,"Strict minus file selection, macro F1 points    /    median and central 95% of eligible draws",.235)
    z=read("27_variability").query("metric=='delta_f1'")
    bars("27b","Variation by source",[("Valence" if k=='Goat' else "Contexts")+", "+s for k,s in zip(z.task,z.source)],
         100*z.sd,"Standard deviation of the paired score difference, macro F1 points",2,margin=.26)
    if (A/'tables/28_curve.csv').exists():
        ss=read("28_curve")
        for tag,task,label in [("28a","IT","Italian context"),("28b","UK","UK context")]:
            a=start(label+" specification curve",.118)
            for j,(key,v) in enumerate(ss.query("task==@task").groupby('support')):
                v=v.sort_values('gap_f1')
                ix=np.arange(len(v))+j*26+1
                c=[C,B][j]
                a.vlines(ix,100*v.lo_f1,100*v.hi_f1,lw=1.15,alpha=.52,color=c)
                a.scatter(ix,100*v.gap_f1,s=14,color=c,label=["Both trackers","Strict quality"][j])
            a.set_xticks([1,12,24,27,38,50],['1','12','24','1','12','24'])
            a.axhline(0,ls="--",color=O,lw=1)
            a.set_ylabel("Macro F1 points",fontsize=9)
            close(a,tag,"Specifications ranked within each support set    /    file minus group score with simultaneous bands",False)
    z=series(read("29_transfer"))
    pair("29a","Transfer to unseen animals",SHORT,z.species_auc,z.family_auc,"Species held out","Family held out","Mean within-animal AUC",.5)
    z=read("29_strata")
    pair("29b","Which targets are included?",['All seven','Domestic','Wild','No goat targets','No goats anywhere'],
         z.species_auc,z.family_auc,"Species held out","Family held out","Equal-species mean within-animal AUC",.5,margin=.26)
    z=series(read("30_conditional"),'Seven species')
    ci("30a","Does stricter selection improve scores?",SHORT+['Seven species'],100*z.delta_f1,100*z.lo,100*z.hi,
       "Strict minus file selection, macro F1 points    /    conditional 95% intervals")
    d=read("30_performance").pivot(index="task",columns="weight",values="delta_f1").loc[SPECIES+["UK paired","Seven species"]]
    pair("30b","Scoring weights change the conclusion",SHORT+["UK contexts","Seven species"],100*d.call,100*d.unit,
         "Equal calls","Equal units","Strict minus file selection, macro F1 points",0)
    return FIGS


if __name__=="__main__":
    render()
    print(len(FIGS),"figures")
