// Aggregate predictions on measured outcomes. Requires the three pinned inputs.
import {readFileSync,writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {createHash} from 'node:crypto'
import {parseArgs} from 'node:util'
import {enumerate,parse,SOURCES} from './external.mjs'

function predict(raw,enumerate,parse){
  const sum=a=>a.reduce((x,y)=>x+y,0), avg=a=>sum(a)/a.length
  const check=(ok,msg)=>{if(!ok)throw Error(msg)}
  const order=(n)=>Array.from({length:n},(_,i)=>i)
  const grid=[.01,.1,1,10]
  const methods=['OptimizedExact','BalanceExact','GreedyLoad','Shuffled','Fixed','Prevalence']
  const records=[],log=[],summary=[],paired=[]
  // Deterministic Fisher-Yates permutations of real group indices only.
  function shuffle(a,seed){
    a=[...a]
    for(let i=a.length-1;i>0;i--){
      seed=(Math.imul(1664525,seed)+1013904223)>>>0
      const j=Math.floor((i+1)*seed/4294967296)
      ;[a[i],a[j]]=[a[j],a[i]]
    }
    return a
  }
  function mixed(ids,groups,k,seed,outer=false){
    for(let j=0;j<100000;j++){
      const f=order(k).map(()=>[])
      shuffle(ids,seed+Math.imul(j,7919)).forEach((id,i)=>f[i%k].push(id))
      if(f.every(t=>[0,1].every(b=>t.some(i=>groups[i].c[b]>0)&&(!outer||ids.filter(i=>!t.includes(i)&&groups[i].c[b]>0).length>=3))))
        return {fold:f,attempts:j+1}
    }
    throw Error("No qualifying assignment")
  }
  function split(ids,groups,seed){
    const c=i=>groups[i].c
    const {profiles,layouts}=enumerate(ids.map(c))
    const pool=layouts.filter(q=>q.mixed)
    const best=(rows,pref)=>rows.reduce((a,b)=>pref(a,b)?a:b)
    const chosen=best(pool,(a,b)=>a.good!==b.good?a.good>b.good:a.worst!==b.worst?a.worst>b.worst:a.cost<=b.cost)
    const balance=best(pool,(a,b)=>a.cost<=b.cost)
    const perm=shuffle(ids,seed)
    const resolve=q=>{
      const f=[[],[],[]]
      q.split.split('|').forEach((w,j)=>{
        const {a,b}=profiles[j]
        const here=perm.filter(i=>c(i)[0]===a&&c(i)[1]===b)
        w.split(' ').forEach((v,k)=>f[k].push(...here.splice(0,+v)))
        check(here.length===0,"residual groups")
      })
      return f
    }
    const greedy=[[],[],[]],loads=[0,0,0]
    for(const i of perm.slice().sort((a,b)=>sum(c(b))-sum(c(a)))){
      const k=loads.indexOf(Math.min(...loads))
      greedy[k].push(i); loads[k]+=sum(c(i))
    }
    const rnd=mixed(ids,groups,3,seed+1)
    return {rules:{OptimizedExact:resolve(chosen),BalanceExact:resolve(balance),GreedyLoad:greedy,Shuffled:rnd.fold},attempts:rnd.attempts}
  }
  function getGroups(panel,s){
    const [header,...lines]=s.trimEnd().split(/\r?\n/)
    const names=header.split(','), by=new Map()
    lines.forEach(l=>{
      const values=l.split(',')
      const r=Object.fromEntries(names.map((v,i)=>[v,values[i]]))
      const key=panel==='voice'?r.name.slice(0,r.name.lastIndexOf('_')):+(r.subject??r.mission)
      const x=panel==='voice'?names.filter(n=>n!=='name'&&n!=='status').map(n=>+r[n]):
        panel==='epil'?[+r.base,+r.age,+(r.trt==='progabide'),+r.period]:[+r.temperature]
      const y=panel==='voice'?+r.status:panel==='epil'?+(+r.y===0):+r.damaged
      const n=panel==='rings'?y+(+r.undamaged):1
      check(x.every(Number.isFinite)&&y>=0&&y<=n&&n>0,"data")
      if(!by.has(key))by.set(key,[])
      by.get(key).push({x,y,n})
    })
    const expected=parse(panel,s)
    return [...by.keys()].sort((a,b)=>a<b?-1:a>b?1:0).map((k,i)=>{
      const rows=by.get(k), c=[sum(rows.map(r=>r.n-r.y)),sum(rows.map(r=>r.y))]
      check(String(c)===String(expected[i]),"group totals")
      return {rows,c}
    })
  }
  function solve(A,g){
    // Cholesky factorization of the positive definite penalized Hessian.
    const n=g.length, x=g.slice()
    for(let i=0;i<n;i++){
      for(let j=0;j<=i;j++){
        let s=A[i][j]
        for(let k=0;k<j;k++)s-=A[i][k]*A[j][k]
        if(i===j)check(s>0,"nonpositive Hessian")
        A[i][j]=i===j?Math.sqrt(s):s/A[j][j]
      }
      for(let j=0;j<i;j++)x[i]-=A[i][j]*x[j]
      x[i]/=A[i][i]
    }
    for(let i=n-1;i>=0;i--){
      for(let j=i+1;j<n;j++)x[i]-=A[j][i]*x[j]
      x[i]/=A[i][i]
    }
    return x
  }
  const dot=(x,b)=>{let s=0;for(let j=0;j<b.length;j++)s+=x[j]*b[j];return s}
  const sigmoid=x=>1/(1+Math.exp(-x))
  let fits=0,maxgrad=0
  function fit(data,C){
    const n=sum(data.map(r=>r.n)),y=sum(data.map(r=>r.y))
    if(!C)return ()=>y/n
    check(y>0&&y<n,"single class")
    const fields=order(data[0].x.length)
    const mu=fields.map(j=>sum(data.map(r=>r.n*r.x[j]))/n)
    const sd=fields.map(j=>Math.sqrt(sum(data.map(r=>r.n*(r.x[j]-mu[j])**2))/n)||1)
    const transform=x=>[1,...fields.map(j=>(x[j]-mu[j])/sd[j])]
    const rows=data.map(r=>({...r,x:transform(r.x)}))
    const d=mu.length+1
    const objective=b=>{
      let value=0
      for(const {x,n,y} of rows){
        const a=dot(x,b)
        value+=n*(Math.max(0,a)+Math.log1p(Math.exp(-Math.abs(a))))-y*a
      }
      return value+sum(b.slice(1).map(z=>z*z))/(2*C)
    }
    let b=new Array(d).fill(0)
    b[0]=Math.log(y/(n-y))
    for(let it=0;it<80;it++){
      const A=Array.from({length:d},()=>new Float64Array(d))
      const g=new Float64Array(d)
      for(let j=1;j<d;j++){g[j]=b[j]/C;A[j][j]=1/C}
      for(const {x,n,y} of rows){
        const p=sigmoid(dot(x,b)),u=n*p-y,w=n*p*(1-p)
        for(let j=0;j<d;j++){
          g[j]+=u*x[j]
          for(let k=0;k<=j;k++)A[j][k]+=w*x[j]*x[k]
        }
      }
      const err=Math.max(...g.map(Math.abs))
      if(err<1e-7){
        fits++;maxgrad=Math.max(maxgrad,err)
        return x=>sigmoid(dot(transform(x),b))
      }
      const step=solve(A,g),cost=objective(b)
      let alpha=1,cand
      do{cand=b.map((x,j)=>x-alpha*step[j]);alpha*=.5}
      while(alpha>1e-9&&objective(cand)>cost+1e-12)
      check(objective(cand)<=cost+1e-9,"descent")
      b=cand
    }
    throw Error("fit failed")
  }
  function evaluate(group,fn){
    const n=sum(group.c)
    let loss=0,tp=0,tn=0,fp=0,fnn=0
    for(const r of group.rows){
      const p=fn(r.x)
      check(p>=0&&p<=1,"probability")
      loss+=2*((r.n-r.y)*p*p+r.y*(1-p)**2)
      if(p>=.5){tp+=r.y;fp+=r.n-r.y}
      else{tn+=r.n-r.y;fnn+=r.y}
    }
    check(tp+tn+fp+fnn===n,"counts")
    return [loss,tp,tn,fp,fnn].map(v=>v/n)
  }
  function metrics(sc){
    const [loss,tp,tn,fp,fn]=order(5).map(j=>avg(sc.map(v=>v[j])))
    return {brier:loss,macro_f1:tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn)}
  }
  for(const [index,panel] of ['voice','epil','rings'].entries()){
    const groups=getGroups(panel,raw[panel]),ids=order(groups.length)
    const data=idx=>idx.flatMap(i=>groups[i].rows)
    check(groups[0].rows[0].x.length===[22,4,1][index],"feature count")
    for(let layout=0;layout<3;layout++){
      const seed=4100003+index*10007+layout*113
      const {fold:outer,attempts}=mixed(ids,groups,4,seed,true)
      const held=Object.fromEntries(methods.map(m=>[m,[]]))
      for(let h=0;h<4;h++){
        const test=outer[h],dev=ids.filter(i=>!test.includes(i))
        const {rules,attempts:inner}=split(dev,groups,seed+76541+h)
        const cache=new Map()
        const fitOn=(idx,c)=>{
          const sorted=idx.slice().sort((a,b)=>a-b),key=sorted.join('_')+'/'+c
          if(!cache.has(key))cache.set(key,fit(data(sorted),c))
          return cache.get(key)
        }
        for(const rule of methods){
          const folds=rules[rule]
          let c=rule==='Fixed'?1:0,risk=[],supported=true
          if(folds){
            check(folds.every(f=>f.length)&&folds.flat().sort((a,b)=>a-b).join()===dev.join(),"leaked or duplicated group")
            for(const f of folds){
              const tr=dev.filter(i=>!f.includes(i))
              if(![0,1].every(b=>tr.some(i=>groups[i].c[b])))supported=false
            }
            if(supported){
              risk=grid.map(q=>avg(folds.flatMap(f=>{
                const fn=fitOn(dev.filter(i=>!f.includes(i)),q)
                return f.map(i=>evaluate(groups[i],fn)[0])
              })))
              c=grid[risk.findIndex(x=>x<=Math.min(...risk)+1e-12)]
            }
          }
          const z={panel,layout,outer:h,rule,outer_attempts:attempts,shuffle_attempts:inner,train:dev.length,test:test.length,success:+supported,C:c||'',inner001:risk[0]??'',inner01:risk[1]??'',inner1:risk[2]??'',inner10:risk[3]??''}
          if(!supported){records.push({...z,brier:'',macro_f1:''});continue}
          const fn=fitOn(dev,c),sc=test.map(i=>evaluate(groups[i],fn))
          held[rule].push(...sc)
          records.push({...z,...metrics(sc)})
        }
      }
      for(const rule of methods){
        const sc=held[rule],N=groups.length
        log.push({panel,layout,rule,N,evaluated:sc.length,...(sc.length===N?metrics(sc):{brier:'',macro_f1:''})})
      }
    }
    for(const rule of methods){
      const rows=log.filter(z=>z.panel===panel&&z.rule===rule&&z.evaluated===z.N)
      const get=k=>rows.length?avg(rows.map(z=>z[k])):''
      const a=records.filter(z=>z.panel===panel&&z.rule===rule)
      const b=records.filter(z=>z.panel===panel&&z.rule===methods[0])
      const other=log.filter(z=>z.panel===panel&&z.rule===methods[0])
      summary.push({panel,rule,complete:rows.length,attempted:3,brier:get('brier'),macro_f1:get('macro_f1')})
      if(rule!==methods[0]){
        const match=rows.filter(z=>other[z.layout].evaluated===z.N)
        const delta=k=>match.map(z=>other[z.layout][k]-z[k])
        const diff=k=>match.length?avg(delta(k)):''
        paired.push({panel,reference:rule,layouts:match.length,delta_brier:diff('brier'),delta_macro_f1:diff('macro_f1'),wins:delta('brier').filter(x=>x< -1e-12).length,ties:delta('brier').filter(x=>Math.abs(x)<=1e-12).length,losses:delta('brier').filter(x=>x>1e-12).length,matched_folds:a.filter((z,j)=>z.success&&b[j].success).length,different_C:methods.indexOf(rule)<4?a.filter((z,j)=>z.success&&b[j].success&&z.C!==b[j].C).length:''})
      }
    }
  }
  const output={}
  for(const [key,rows] of Object.entries({folds:records,layouts:log,summary,paired})){
    const cols=Object.keys(rows[0])
    output['41p_'+key+'.csv']=[cols.join(','),...rows.map(z=>cols.map(k=>typeof z[k]==='number'&&!Number.isInteger(z[k])?z[k].toFixed(12):z[k]).join(','))].join('\n')+'\n'
  }
  return {output,fits,maxgrad}
}

const {values}=parseArgs({options:{external:{type:'string'},check:{type:'boolean'}}})
if(!values.external)throw Error('Pass --external PATH to the directory populated by external.mjs --download')
const raw={}
for(const [panel,[,sha]] of Object.entries(SOURCES)){
  const bytes=readFileSync(join(values.external,panel+'.csv'))
  if(createHash('sha256').update(bytes).digest('hex')!==sha)throw Error(panel+' hash mismatch')
  raw[panel]=bytes.toString('utf8')
}
const {output,fits,maxgrad}=predict(raw,enumerate,parse)
for(const [file,data] of Object.entries(output)){
  const path=join('validation','tables',file)
  if(values.check){
    const saved=readFileSync(path,'utf8').trimEnd().split(/[\n,]/),now=data.trimEnd().split(/[\n,]/)
    if(saved.length!==now.length||saved.some((v,i)=>v!==now[i]&&(!v||!now[i]||!(Math.abs(+v-Number(now[i]))<1e-8))))throw Error(path+' differs')
  }else writeFileSync(path,data)
}
console.log({fits,maxgrad})
