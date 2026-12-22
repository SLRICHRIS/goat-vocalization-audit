"""Typeset a release-specific report with two live vector plots per study page."""
import io
import textwrap
from pathlib import Path
import fitz
import matplotlib as mpl
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from graphics import render, A, G, read, K, C, O, S, F, L, B

for key,font in [('Body','DejaVuSans'),('Bold','DejaVuSans-Bold'),('Serif','DejaVuSerif')]:
    pdfmetrics.registerFont(TTFont(key,str(Path(mpl.get_data_path())/'fonts'/'ttf'/(font+'.ttf'))))

OUT=A/'Goat_Model_Selection_Audit_A19_A30.pdf'
W,H=624,854
URL="https://github.com/SLRICHRIS/goat-vocalization-audit/tree/main/audit/"
pages=[]


def data_text():
    e=read("20_summary").query("metric=='Brier'")
    m=e.groupby("model")['mean'].mean()
    b=read('27_paired').query("task=='UK paired' and metric=='f1'").set_index("method")
    f,r=b.loc['frozen'],b.loc['refit']
    v=read('28_support')
    def counts(task,what):
        return ' and '.join(str(int(v[(v.task==task)&(v.support==s)][what].iloc[0])) for s in ('both','strict'))
    return [
    ("Which model does validation favour?",
     "Across seven valence tasks, the preferred configuration changed in 58 of 84 decisions. On the same unseen animals, these frequent changes produced a small average gain. Page 14 reports the performance comparison.",
     "Each task had three partitions with four outer folds apiece. Inner selection used the same class counts in file and whole-group folds. The Italian selectors chose the full random forest in every fold. The ten UK goats produced nine changes in twelve decisions.",
     "The earlier comparison involved two models. Four of seven species changed winners with equal call weights. Only two changed with equal animal weights. These descriptive results motivated the four-candidate nested experiment above.",
     "selection"),
    ("What does a familiar source buy?",
     "We kept 754 Italian test clips fixed and swapped matching training groups. Both members of every pair shared a context and supplied the same training count. All detected training excerpts linked to test audio were excluded.",
     f"Across four pairing maps, familiarity reduced class-balanced Brier loss by {m['Forest']:.4f} for the forest and {m['Logistic']:.4f} for logistic regression. Each row uses 50 complementary allocations. The whiskers describe these allocations within this archive.",
     "The local check swaps one pair at a time, then compares the absolute change in the score distribution on that pair and other groups from its context. Only seven pairs cover social isolation. Across the eight contexts, forest macro F1 rose by 8.68 points on average.",
     "exposure"),
    ("Can the caller alone explain the gain?",
     "Each trial held back one real call per label and compared training on other calls from that animal with calls from a matched donor. The final test pair stayed identical. Label weights changed independently of this swap.",
     "Of 167 animals, 104 supplied both valence labels. Requiring a second call of each type left 90 animals. The separate UK experiment had six eligible goats. Each caller contributed 40 swaps with real recordings.",
     "Across species, the mean reduction in Brier loss was 0.0039 with observed frequencies and 0.0149 after balancing. In the UK context task it fell from 0.0409 to 0.0216. These contrasts can still reflect recording conditions.",
     "animals"),
    ("How influential was goat 99030?",
     "One goat supplied 163 of the 232 paired calls, including 146 of 166 isolation calls. Removing it from training also changed the total weight in the original logistic objective, altering the effective penalty.",
     "On the same nine evaluation goats, the original loss of 14.20 accuracy points became 8.33 or 11.42 after matching the total weight in both fits. Under equal-call tree training, accuracy rose but AUC fell. A threshold and a ranking answer different questions.",
     "At fixed total weight 100, omitting 99030 reduced balanced accuracy by 10.96 points. Every bar compares predictions on the same nine remaining animals with and without the omitted animal in development. Different bars use different evaluation sets.",
     "stability"),
    ("How much can a small cohort change?",
     "We refitted the model for every way of removing one to five goats. These 637 overlapping subsets measure sensitivity to the observed cohort. They cannot supply 637 independent tests.",
     "The smallest exclusion that brought accuracy to 50% or below removed three animals. With five removed, accuracy ranged from 37.22% to 88.00%. The full ten-goat reference here uses fixed total weight 100.",
     "All 31 configurations at or below 50% excluded 99030. The best configuration also excluded this goat. Boxes show the middle half of configurations, whiskers extend to observations within 1.5 interquartile ranges and circles mark more extreme cases.",
     "stability"),
    ("More animals or more calls?",
     "We doubled the number of training animals and halved the calls per animal, keeping the call count, class balance and test caller fixed. Both strategies sampled the same pool of eligible animals.",
     "With four training calls, mean balanced accuracy rose from 56.33% to 59.33% across species. Brier loss improved from 0.3831 to 0.3510. Both forecasts still scored worse than assigning probability 0.5, which has loss 0.25.",
     "The data supported 69 of 192 designs. Each dot represents one task and feasible allocation, averaged over held-out animals and 24 paired draws. The species contributing at larger budgets differ, limiting comparisons across the horizontal axis.",
     "animals"),
    ("Which changes occur within an animal?",
     "Random intercepts and context slopes separate differences between callers from shifts within callers. Ratios above one indicate longer or higher-frequency calls under positive valence, or during isolation in the separate UK comparison.",
     "Pooling UK calls suggested 8.6% longer active duration in isolation. Equal goat weights gave a ratio of 0.977 and the mixed model gave 0.986. Only four goats showed an increase. A near-zero fitted slope variance can reflect limited information.",
     "Across 16 paired sign tests, pig duration and both wild boar features survived Holm correction. Neither UK feature did. These associations concern the recording protocols. Five of the 16 primary mixed fits reached a variance boundary.",
     "stability"),
    ("What can a shortcut predict?",
     "We tested metadata separately from the acoustic models. We then returned to all 4,147 original Italian WAV files, checked their hashes and measured power and spectral centroid in four frequency bands.",
     "The Italian filename token identified all eight classes perfectly, even with linked groups held out. Its segment suffix performed poorly. Identity lookup fell back to the training prior on new groups. These controls do not show that an audio model used names.",
     "The eight-feature spectral model reached 32.23% macro F1 on unseen recording groups. Dropping the highest band cost 4.41 points. The band could capture background, equipment or voice. Verified background-only segments are unavailable.",
     "exposure"),
    ("What changes when models are refitted?",
     "We resampled complete animals and repeated preprocessing, feature ranking, candidate choice and threshold selection in two UK tasks. Fixed-prediction and retrained estimates use the same feasible draws.",
     f"Of 256 context draws, {int(r.valid)} were usable. The middle 95% of score changes spanned {f.lo*100:+.2f} to {f.hi*100:+.2f} points when predictions were held fixed. After full retraining, the range widened to {r.lo*100:+.2f} to {r.hi*100:+.2f} points. These are descriptive ranges for one partition.",
     "All 89 UK context draws without goat 99030 lacked isolation in a training fold. Two more had too few inner folds. The reported range therefore applies only to draws retaining this goat. The 12 split and 12 model runs per task vary a single seed at a time.",
     "selection"),
    ("Does the split effect survive other choices?",
     "We crossed two panels, three pitch choices, two learners and two scoring weights. Each cohort compares identical test rows. Every vertical line shows a simultaneous band for its 48-contrast family, including the companion Brier results.",
     f"With both pitch estimates available and then with strict quality checks, {counts('IT','positive_f1')} of 24 Italian F1 gaps favoured the file split. The lower band exceeded zero for {counts('IT','lower_above_zero_f1')}, respectively. Bands resample whole groups and hold predictions fixed.",
     f"The equivalent UK counts were {counts('UK','positive_f1')} positive and {counts('UK','lower_above_zero_f1')} with lower bounds above zero. The strict filter left only five paired goats. All possible empirical resampling counts were included with their exact probabilities.",
     "curve"),
    ("Can the signal cross a species boundary?",
     "The test used only animals observed under both valence labels. We compared training without the target species with removing its whole taxonomic family, using the same 104 test animals across seven species.",
     "Mean within-animal AUC was 0.5924 with the target species withheld and 0.5939 with its family withheld. The conditional hierarchical mean difference was +0.0073 with a 95% credible interval from −0.0419 to +0.0524.",
     "Removing goat observations from training and testing changed the raw family-minus-species difference to −0.0107. The two wild species and five domestic species differ in many other ways. A domestication effect cannot be inferred.",
     "animals"),
    ("What should a researcher choose?",
     "We compared the two selected models on exactly the same unseen animals. Grouped selection raised mean animal-weighted macro F1 from 60.73% to 61.17%. The 0.45-point gain is calculated before rounding.",
     "The seven-species 95% range spans −1.40 to +2.34 points. It conditions on the fitted predictions and these species. The three partitions gave changes of +1.52, −2.38 and +2.20 points. The sample cannot establish a reliable average improvement.",
     "Weighted by calls, the mean change was −1.22 points. The UK context result also changed sign. Choose the scoring unit before training and retain an independent outer evaluation at that unit, even when the inner selection rules perform similarly.",
     "selection")]


def draw():
    figures=render()
    assert len(figures)==24
    buf=io.BytesIO()
    pdf=Canvas(buf,pagesize=(W,H),pageCompression=1,invariant=True)
    pdf.setTitle("Choosing animal sound classifiers | A19–A30")
    def text(x,t,s,size=11,font='Body',color=K,where='left'):
        pdf.setFillColor(HexColor(color))
        pdf.setFont(font,size)
        width=pdfmetrics.stringWidth(s,font,size)
        assert width< W-38 and (x+width<W-28 if where=='left' else x-width>28),s
        (pdf.drawString if where=='left' else pdf.drawRightString)(x,H-t,s)
    def line(y):
        pdf.setLineWidth(.65)
        pdf.setStrokeColor(HexColor(L))
        pdf.line(39,H-y,W-39,H-y)
    def box(x,y,w,h,color):
        pdf.setFillColor(HexColor(color))
        pdf.rect(x,H-y-h,w,h,fill=1,stroke=0)
    def para(y,s,size=11,leading=16,w=540,x=40,font="Body",color=K,limit=4):
        lines=[]
        a=''
        for token in s.split():
            z=(a+' '+token).strip()
            if pdfmetrics.stringWidth(z,font,size)>w:
                lines.append(a)
                a=token
            else:
                a=z
        lines.append(a)
        assert len(lines)<=limit,(lines,len(lines))
        for i,k in enumerate(lines):
            text(x,y+i*leading,k,size,font,color)
    def frame(n,label,link=""):
        box(39,29,13,12,C)
        text(61,39,"BIOACOUSTICS    /    MODEL SELECTION AUDIT",9,'Bold',B)
        text(W-39,39,label,9,'Bold',C,'right')
        line(53)
        line(805)
        text(40,825,"22 DEC 2026     /     "+("METHODS     •     "+link.upper() if link else "GOAT VOCALISATIONS     •     A19–A30"),8.6,'Bold',S)
        text(W-40,825,f"{n:02d}    /    15",9,'Bold',K,'right')
    frame(1,"RESEARCH REPORT     /     A19–A30")
    text(39,103,"Choosing classifiers for",32,"Serif")
    text(39,144,"unfamiliar animals",32,"Serif")
    para(181,"How training groups, caller identity and scoring weights change the way we evaluate animal vocalisations.",14,20,font="Bold",color=B)
    box(39,238,546,129,K)
    text(57,278,"58 of 84",27,"Bold","#FFFFFF")
    text(335,278,"+0.45 points",25,"Bold","#92E1CE")
    para(303,"The two validation rules often selected different models in the same training data.",10.6,15,238,57,color="#FFFFFF")
    para(303,"Mean macro F1 gain on unseen animals. The conditional 95% range was −1.40 to +2.34 points.",10.6,15,235,335,color="#FFFFFF")
    text(39,409,"The result depends on what counts equally",16,"Bold")
    para(434,"We tested the two choices on the same animals. Assigning each animal equal weight gave a small average advantage to grouped selection. Assigning each call equal weight reversed the mean difference to −1.22 points. Neither summary establishes a universally superior selection rule.",11.7,17.5,limit=5)
    line(523)
    text(40,552,"Scope of the evidence",15,"Bold")
    for y,a,b in [(589,"4,147","Italian calls across eight contexts, grouped by inferred recording source."),
                  (636,"232","UK calls from ten goats observed in both isolation and food frustration."),
                  (683,"2,592","Screened calls from 167 animals across seven valence tasks, including the UK goats.")]:
        text(40,y,a,16,"Bold",C)
        para(y-3,b,10.7,15,442,137,limit=2)
    box(39,724,546,55,F)
    para(745,"Retrospective analysis of VOCAPRA and OpenFARM. All models use recorded calls and derived measurements. The archives cannot establish a universal isolation signal or performance on a new farm.",10,14,514,51,limit=3)
    pdf.showPage()
    frame(2,"DESIGN     /     HOW TO READ THE RESULTS")
    text(39,99,"Two questions, two tests",25,'Serif')
    para(130,"The inner test chooses a model. The outer test measures how well the choice works on animals or recording groups that neither selection method has seen.",12,18)
    steps=[
      ("01","Reserve whole groups","For each of three partitions, assign every animal to one of four outer folds. In Italy use linked recording groups because caller identities are missing. A shared waveform may capture a voice, background or both."),
      ("02","Choose inside the training data","Compare two logistic and two tree configurations using three inner folds. Shuffle files within labels for one policy and keep groups intact for the other. This preserves the original validation class counts. Choose feature rankings and binary cutoffs inside development."),
      ("03","Compare on the same outer calls","Pool outer predictions within each repeat, calculate class-averaged F1 and average repeats. Equal unit weighting assigns each call the reciprocal of its group size. A second score gives every call equal weight. Report task-level results before averaging species."),
      ("04","Distinguish sources of uncertainty","A30 resamples animals with predictions fixed. A27 repeats model selection on resampled UK training data and records failures. A20 varies source allocation within the Italian archive. The three calculations answer different questions."),
      ("05","Keep related tests together","The 16 paired feature tests in A25 use Holm adjustment. A28 calculates joint bands within four cohorts. The other comparisons are exploratory. A partition, an algorithm seed or an animal subset does not add independent biological observations.")]
    for i,(num,title,desc) in enumerate(steps):
        y=211+i*111
        line(y-27)
        text(40,y,num,14,'Bold',C)
        text(88,y,title,13,'Bold',B)
        para(y+21,desc,10.5,14.4,495,88,limit=5)
    text(40,776,"The UK tasks overlap. The two goat archives share only the social isolation label.",10,'Bold',C)
    pdf.showPage()
    body=data_text()
    for i,(title,intro,first,second,doc) in enumerate(body):
        num=19+i
        frame(i+3,"STUDY     /     A"+str(num),doc)
        text(39,92,title,20.5,"Serif")
        para(119,intro,11.1,15.3,limit=4)
        line(174)
        para(411,first,10.5,14.8,limit=4)
        line(474)
        para(713,second,10.5,14.8,limit=5)
        pdf.showPage()
    frame(15,"PROVENANCE     /     INTERPRETATION")
    text(39,100,"What the evidence supports",24,'Serif')
    para(131,"A change in model rank, a change in an evaluation score and a change in performance after selection are separate observations. The experiments show why each needs its own test.",11.5,17)
    entries=[
      ("Limits on biological claims","The UK recording setting can vary with context. Italian names encode context but cannot identify an animal, time or farm. No verified background labels or independent third collection were available. Claims about emotion, cause and deployment remain open."),
      ("What was known in advance","Initial rankings, the dominant goat and preliminary weight comparisons were already known. The dated analysis plan precedes the new fits. We made no claim of preregistration or independent replication. The A prefix distinguishes this series from the parallel archive analyses."),
      ("Reading the scores","F1 balances precision and recall within classes. AUC measures ranking. For two labels, A21, A22, A23, A24 and the A26 exchange check use one probability for Brier loss. A19, A20, the A26 control panel and A27–A30 selection or split tables sum errors over classes. Lower loss is better."),
      ("Data and attribution","Ntalampiras et al., Goat Bleatings, Zenodo 7530401 (2023). Lefèvre, Sypherd and Briefer, ungulate vocalisations, Zenodo 14636641 (2025), prepared by OpenFARM. UK protocol by Briefer, Tettamanti and McElligott (2015). See the linked documentation for access conditions and full citations."),
      ("Materials and verification","The release includes five technical reports, 24 vector figures, the tables, code and input checksums. Run python audit/run.py from the repository root to verify the archived results. The detailed reports describe the different uncertainty calculations and limitations.")]
    for j,(label,desc) in enumerate(entries):
        y=219+j*108
        line(y-25)
        text(40,y,label,13,'Bold',B)
        para(y+20,desc,10.6,14.6,limit=5)
    text(39,765,"Open the analysis repository and supporting reports",11.5,"Bold",C)
    pdf.save()
    doc=fitz.open(stream=buf.getvalue(),filetype='pdf')
    assert len(doc)==15
    for i,(title,_,__,___,link) in enumerate(body):
        page=doc[i+2]
        for t,k in [(183,'a'),(485,'b')]:
            src=fitz.open(stream=figures[str(i+19)+k][1],filetype="pdf")
            page.show_pdf_page(fitz.Rect(39,t,585,t+205.6),src,0)
        page.insert_link({"kind":fitz.LINK_URI,"uri":URL.replace('/tree/','/blob/')+'docs/'+link+'.md',"from":fitz.Rect(39,806,390,836)})
    doc[14].insert_link({"kind":fitz.LINK_URI,"uri":URL,"from":fitz.Rect(39,745,530,776)})
    doc.set_toc([[1,"Study summary",1],[1,"Experimental design",2]]+
                [[1,f"A{i+19}   "+item[0],i+3] for i,item in enumerate(body)]+[[1,"Provenance and interpretation",15]])
    doc.subset_fonts()
    doc.save(OUT,garbage=4,deflate=True)
    index=['# Figures by analysis','', 'Each plot is a vector graphic. The [report](../'+OUT.name+') explains both panels for each analysis.','']
    for i,(name,*_) in enumerate(body):
        index.extend([f'## A{i+19} · {name}',''])
        for k in ['a','b']:
            code=str(i+19)+k
            index.extend([f'![{figures[code][0]}]({code}.svg)',''])
    (G/'README.md').write_text('\n'.join(index))
    print('Saved',OUT)


if __name__=='__main__':
    draw()
