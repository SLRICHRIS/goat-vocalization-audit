import {readFileSync,writeFileSync} from 'node:fs'
function draw(read){
  const files={}
  const csv=name=>{
    const a=read(name+'.csv').trim().split(/\r?\n/),keys=a.shift().split(',')
    return a.map(line=>Object.fromEntries(line.split(',').map((x,i)=>[keys[i],x===''?null:isNaN(+x)?x:+x])))
  }
  const ink='#102e47',teal='#007665',rust='#af441c',blue='#365caa',light='#d9e7ec',slate='#415e70',mint='#eef7f5'
  const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
  const pct=(v,k=1)=>(v*100).toFixed(k)+'%'
  const fmt=(v,k=4)=>((v>0?'+':'')+v.toFixed(k)).replace('-','−')
  let svg='',H=0
  function txt(x,y,msg,size=18,fill=ink,weight=400,anchor='start'){
    svg+=`<text x="${x}" y="${y}" fill="${fill}" font-size="${size}" font-weight="${weight}" text-anchor="${anchor}">${esc(msg)}</text>\n`
  }
  function line(x,y,u,v,color=light,w=1,dash='none'){
    svg+=`<line x1="${x}" y1="${y}" x2="${u}" y2="${v}" stroke="${color}" stroke-width="${w}" stroke-dasharray="${dash}"/>\n`
  }
  function dot(x,y,c,r=6){
    svg+=`<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" stroke="white" stroke-width="1.4"/>\n`
  }
  function rect(x,y,w,h,fill){svg+=`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}"/>\n`}
  function begin(phase,title,desc,h=610){
    H=h;svg=`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 ${h}" width="1200" height="${h}" role="img" aria-labelledby="t d" font-family="DejaVu Sans, Arial, sans-serif"><title id="t">${esc(title)}</title><desc id="d">${esc(desc)}</desc>\n`
    rect(0,0,1200,h,'white');rect(0,0,1200,7,teal)
    txt(43,44,'PHASE '+phase+'     /     GROUPED VALIDATION',15,teal,700)
    txt(1158,44,'23 DEC 2026',15,slate,600,'end')
    txt(43,87,title,30,ink,700);txt(43,121,desc,18,slate)
  }
  function end(file,foot){
    line(43,H-56,1158,H-56)
    txt(43,H-23,foot,16,slate)
    if(/NaN|undefined|Infinity/.test(svg))throw Error(file)
    files[file+'.svg']=svg+'</svg>\n'
  }
  const panels=['voice','epil','rings'],names=['Voice prefixes','Seizure visits','O-ring missions']
  const tasks=['UK paired','UK nine',"Przewalski's horse"],labels=['UK paired','UK excluding 99030','Przewalski’s horse']
  const a=csv('39a_summary').filter(z=>z.metric==='delta')
  const get=(task,gate)=>a.find(z=>z.task===task&&z.primary&&z.gate===gate)
  begin('39A','An interval can cover the target only if it is issued','Each row uses all subsets of the stated size across three layouts. The dashed line marks the nominal 95% level.',610)
  const chart=x=>385+(x-.75)*2950
  for(let x of [.75,.8,.85,.9,.95,1]){
    line(chart(x),189,chart(x),526,x===.95?ink:light,1.5,x===.95?'5 4':'none')
    txt(chart(x),178,pct(x,0),16,slate,500,'middle')
  }
  tasks.forEach((task,i)=>{
    let z=get(task,'preserve_both'),u=get(task,'all'),y=216+112*i
    txt(45,y,labels[i]+'  ·  '+z.m+' of '+z.N,16,ink,700)
    txt(45,y+32,z.issued.toLocaleString('en-US')+' / '+z.total.toLocaleString('en-US')+' issued',17,slate)
    txt(45,y+63,z.covered.toLocaleString('en-US')+' containing the target',17,slate)
    ;[[u.conditional,'All',blue],[z.conditional,'Issued',teal],[z.joint,'Joint',rust]].forEach(([v,k,c],j)=>{
      const yy=y+30*j
      txt(362,yy,k,16,c,600,'end');line(385,yy-5,chart(v),yy-5,c,3)
      dot(chart(v),yy-5,c);txt(chart(v)+13,yy+1,pct(v),16,c,700)
    })
  })
  end('39a_coverage','All uses no filter. Issued and Joint require both saved rules to run, dividing hits by issued intervals and all attempts, respectively.')
  begin('39A','Coverage depends on how many animals remain','Each point is an exact frequency over observed subsets. Fitted predictions remain fixed within each layout.',580)
  ;[['No filter',blue],['Among issued',teal],['Issued and covers',rust]].forEach(([s,c],i)=>{
    line(46+i*268,161,81+i*268,161,c,4);txt(91+i*268,167,s,17,c,700)
  })
  tasks.forEach((task,i)=>{
    const x=84+i*380,z=a.filter(q=>q.task===task&&q.gate==='all')
    const xx=m=>x+(m-3)*290/(z.at(-1).m-3),yy=v=>450-v*211
    txt(x,212,labels[i],19,ink,700)
    for(const j of [0,.25,.5,.75,1]){
      line(x,yy(j),x+290,yy(j));txt(x-10,yy(j)+5,pct(j,0),14,slate,400,'end')
    }
    line(x,yy(.95),x+290,yy(.95),slate,1,'4 4')
    for(const q of z)txt(xx(q.m),476,q.m,15,slate,400,'middle')
    ;[['all','conditional',blue],['preserve_both','conditional',teal],['preserve_both','joint',rust]].forEach(([gate,k,c],j)=>{
      let last=null
      for(const v of a.filter(q=>q.task===task&&q.gate===gate)){
        if(v[k]===null){last=null;continue}
        const point=[xx(v.m),yy(v[k])]
        if(last)line(...last,...point,c,2.7,j===1?'6 3':'none')
        dot(...point,c,6-j);last=point
      }
    })
  })
  txt(600,507,'Number of distinct animals retained',16,slate,500,'middle')
  end('39a_size','Both saved rules must remain feasible for the two filtered curves. Their denominators differ. Overlapping points reflect equal rates.')
  const layouts=csv('39a_layouts').filter(z=>z.primary&&z.metric==='delta'&&z.gate==='all')
  begin('39A','The full-panel difference changes across outer layouts','Optimized minus GroupKFold in mean summed Brier loss. Lower values favor optimization.',576)
  const X=v=>735+v*2450
  for(let v of [-.15,-.1,-.05,0,.05,.1,.15]){
    line(X(v),188,X(v),490,v===0?ink:light,v===0?2:1)
    txt(X(v),175,fmt(v,2),16,slate,500,'middle')
  }
  tasks.forEach((t,i)=>{
    const y=222+i*101
    txt(43,y+23,labels[i],16,ink,700)
    layouts.filter(q=>q.task===t).forEach(({layout,target},j)=>{
      let yy=y+27*j,c=[teal,blue,rust][j]
      txt(272,yy+4,'L'+layout,15,c,600,'end')
      line(X(0),yy,X(target),yy,c,3);dot(X(target),yy,c,5)
      txt(X(target)+(target<0?-12:12),yy+5,fmt(target),15,c,700,target<0?'end':'start')
    })
  })
  end('39a_targets','L0, L1 and L2 hold out different groups together. The two UK panels overlap. The horse panel measures valence.')
  const gaps=csv('39b_gap_excerpt')
  begin('39B','The original UK advantage shrinks after retraining','Each point averages the Optimized minus GroupKFold Brier gap across every deletion of that size on outer layout 0.',600)
  ;[['Rebuild folds',teal],['Keep folds',rust]].forEach(([t,c],i)=>{
    line(45+230*i,165,87+230*i,165,c,4);txt(99+i*230,171,t,17,c,600)
  })
  for(const [j,name] of [tasks[0],tasks[2]].entries()){
    const left=120+j*560,x=v=>left+188*v,y=v=>320-1540*v
    txt(left,197,labels[j*2],19,ink,700)
    for(const n of [-.1,-.05,0,.05]){
      line(left-14,y(n),left+399,y(n),n===0?ink:light)
      txt(left-27,y(n)+5,fmt(n,2),16,slate,400,'end')
    }
    for(const [k,mode] of ['rebuild','preserve'].entries()){
      const g=gaps.filter(z=>z.task===name&&z.mode===mode)
      const vs=[g[0].target,...g.map(z=>z.mean_refit)],c=[teal,rust][k]
      for(let i=1;i<3;i++)line(x(i-1),y(vs[i-1]),x(i),y(vs[i]),c,3,k?'6 4':'none')
      vs.forEach((v,i)=>{dot(x(i),y(v),c,6);if(!i&&k)return
        txt(x(i),y(v)+(i?(v>=gaps.find(q=>q.task===name&&q.mode!==mode&&q.deleted===i).mean_refit?-14:25):(v>0?25:-14)),fmt(v,4),15,c,700,'middle')
      })
    }
    ;['All animals','Omit one','Omit two'].forEach((v,i)=>txt(x(i),521,v,16,slate,500,'middle'))
  }
  end('39b_means','UK averages use 10 single and 45 double omissions. Horse averages use 15 and 105. Points use the retained rounded results.')
  const support=csv('41s_summary')
  begin('41','Exact balance and exact support can disagree','Probability that every training fold keeps both labels when whole groups are resampled. Higher is better.',633)
  const sx=v=>327+(v-.96)*18300
  for(let v of [.96,.97,.98,.99,1]){
    line(sx(v),193,sx(v),553);txt(sx(v),177,pct(v,0),16,slate,400,'middle')
  }
  for(let [i,panel] of panels.entries()){
    const y=218+i*122
    txt(43,y+39,names[i],18,ink,700)
    for(const [j,key] of ['Shuffled','BalanceExact','OptimizedExact','LeaveOneOut'].entries()){
      const q=support.find(z=>z.panel===panel&&z.rule===key),c=[slate,blue,teal,rust][j],yy=y+25*j
      txt(307,yy,['Shuffle','Balance','Optimized','Leave one out'][j],15,c,600,'end')
      line(sx(.96),yy-5,sx(q.mean),yy-5,c,2.5);dot(sx(q.mean),yy-5,c,5.6)
      txt(sx(q.mean)+10,yy,pct(q.mean,3),15,c,700)
    }
  }
  end('41_support','The axis begins at 96%. Leave-one-group-out changes both the training fraction and the number of fits per candidate.')
  const p=csv('41p_summary'),r=csv('41p_paired').filter(z=>z.reference==='BalanceExact')
  begin('41','Improved training support did not predict a consistent gain','OptimizedExact compared with BalanceExact. The two columns have different scales and opposite preferred directions.',546)
  const a1=v=>312+v*468,a2=v=>884+v*147000
  txt(310,169,'Support change  ·  percentage points',17,ink,700)
  txt(750,169,'Brier change  ·  lower is better',17,ink,700)
  for(const v of [0,.2,.4,.6]){line(a1(v),221,a1(v),465,v?light:ink);txt(a1(v),208,fmt(v,1),15,slate,500,'middle')}
  for(const v of [-.0005,0,.0005,.001,.0015]){line(a2(v),221,a2(v),465,v?light:ink);txt(a2(v),208,fmt(v,4),14,slate,500,'middle')}
  for(const [i,panel] of panels.entries()){
    const y=258+i*83,z=r.find(z=>z.panel===panel)
    const v=support.find(q=>q.panel===panel&&q.rule==='BalanceExact').mean_difference*100
    txt(43,y,names[i],19,ink,700);txt(43,y+25,z.different_C+' of 12 choices differed',15,slate)
    for(const [fn,val,c,n] of [[a1,v,teal,5],[a2,z.delta_brier,z.delta_brier>0?rust:blue,7]]){
      line(fn(0),y+6,fn(val),y+6,c,4);dot(fn(val),y+6,c,7)
      txt(fn(val),y-10,fmt(val,n),16,c,700,'middle')
    }
  }
  end('41_tradeoff','Support comes from complete-panel design counts. Prediction uses three four-fold outer layouts and freshly optimized inner folds.')
  begin('41','Held-out loss across six selection and reference rules','Each entry averages three layouts. Compare rules within a column. Lower summed Brier loss is better.',596)
  const rules=['OptimizedExact','BalanceExact','GreedyLoad','Shuffled','Fixed','Prevalence']
  const title=['Optimized','Exact balance','Greedy load','Shuffled','Fixed logistic','Training prevalence']
  for(let i=0;i<3;i++)txt(427+292*i,185,names[i],19,ink,700,'middle')
  rules.forEach((rule,i)=>{
    let y=226+50*i
    if(i%2===0)rect(43,y-26,1110,48,mint)
    txt(55,y+4,title[i],18,ink,600)
    panels.forEach((panel,j)=>{
      const q=p.find(z=>z.panel===panel&&z.rule===rule),x=300+292*j
      const best=q.brier===Math.min(...p.filter(z=>z.panel===panel).map(z=>z.brier))
      const color=best?teal:blue
      rect(x,y-7,q.brier*365,12,color);txt(x+235,y+5,q.brier.toFixed(6),17,best?teal:ink,best?700:400,'end')
    })
  })
  end('41_prediction','Bars start at zero. Green identifies the lowest observed mean loss for that panel. The archive tasks have different outcome frequencies.')
  return files
}
const files=draw(name=>readFileSync('validation/tables/'+name,'utf8'))
for(const [file,data] of Object.entries(files)){
  const path='validation/figures/'+file
  if(process.argv.includes('--check')){
    if(readFileSync(path,'utf8')!==data)throw Error(file+' mismatch')
  }else writeFileSync(path,data)
}
