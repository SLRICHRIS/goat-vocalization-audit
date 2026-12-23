// Run from the repository root under Node 20 or later.
import {readFileSync, writeFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
function finite(read){
  // Input CSVs use simple unquoted fields. Fail if the upstream schema changes.
  const demand=(x,why)=>{if(!x)throw Error(why)}
  const input=path=>{
    const lines=read(path).trimEnd().split(/\r?\n/), fields=lines.shift().split(',')
    return lines.map(line=>{
      const a=line.split(',')
      demand(fields.length===a.length&&!line.includes('"'),"CSV schema "+path)
      return Object.fromEntries(fields.map((k,j)=>[k,a[j]]))
    })
  }
  const scores=input('partitions/tables/35_predictions.csv.gz')
  const plans=input('partitions/tables/35_assignments.csv.gz')
  const old=input('partitions/tables/35_nested.csv')
  const rebuild=input('generalization/tables/38_exact.csv')
  const output={},audit=[],inclusion=[],units=[],detail=[],pooled=[]
  const sum=a=>a.reduce((x,y)=>x+y,0),avg=a=>a.length?sum(a)/a.length:null
  const ratio=(n,d)=>d?n/d:null
  function C(n,k){
    if(k<0||k>n)return 0
    let x=1
    for(let i=1;i<=k;i++)x=x*(n+1-i)/i
    return x
  }
  function onto(n,m){
    let v=0n
    for(let j=0;j<=m;j++)v+=BigInt((-1)**(m-j)*C(m,j))*BigInt(j)**BigInt(n)
    return v
  }
  // Student quantiles, indexed by degrees of freedom. Checked by CDF integration.
  const t=[null,null,4.302652729696142,3.182446305284263,2.7764451051977987,2.570581835636305,2.4469118511449692,2.3646242515927844,2.306004135204166,2.2621571628540993,2.2281388519649385,2.200985160082949,2.1788128296634177,2.1603686564610127]
  function intcos(k,x){
    if(k===0)return x
    if(k===1)return Math.sin(x)
    return (Math.sin(x)*Math.cos(x)**(k-1)+(k-1)*intcos(k-2,x))/k
  }
  for(let k=2;k<t.length;k++){
    const q=intcos(k-1,Math.atan(t[k]/Math.sqrt(k)))/intcos(k-1,Math.PI/2)
    demand(Math.abs(q-.95)<1e-9,"t critical value")
  }
  function contains(N,K,m,x){
    let left=0,right=0
    for(let j=0;j<=m;j++){
      const h=C(K,j)*C(N-K,m-j)
      if(j<=x)left+=h
      if(j>=x)right+=h
    }
    return 40*Math.min(left,right)>=C(N,m)
  }
  const opt="Optimized",base="GroupKFold",fixed="Fixed logistic"
  const tasks=["UK paired","UK nine","Przewalski's horse"]
  const gates=['all','preserve_optimized','preserve_group','preserve_both','fresh_mixed']
  const counts=(v)=>{let n=0;while(v){v&=v-1;n++}return n}
  const mask=a=>a.reduce((b,i)=>b|(1<<i),0)
  const dot=(a,b)=>sum(a.map((x,i)=>x*b[i]))
  for(const task of tasks){
    const taskScores=scores.filter(z=>z.task===task&&[opt,base,fixed].includes(z.rule))
    const N=Math.max(...taskScores.map(z=>+z.unit))+1
    demand(N===[10,9,15][tasks.indexOf(task)],"unit count")
    const U=Array.from({length:N},(_,i)=>i)
    const bySize=Array.from({length:N+1},()=>[])
    for(let b=1;b<1<<N;b++)bySize[counts(b)].push(b)
    const controls=U.map((_,j)=>onto(N,j+1))
    for(let layout=0;layout<3;layout++){
      const rows=taskScores.filter(x=>+x.rep===layout)
      const design=plans.filter(z=>z.task===task&&+z.rep===layout&&[opt,base].includes(z.rule))
      const meta=U.map(i=>{
        const a=design.filter(z=>+z.unit===i)
        const calls=rows.filter(z=>+z.unit===i&&z.rule===opt)
        const id=a[0].animal_id,h=+calls[0].outer
        const c=[0,1].map(j=>calls.filter(z=>+z.label===j).length)
        demand(a.length===6&&a.every(z=>z.animal_id===id&&+z.outer!==h&&+z.class0===c[0]&&+z.class1===c[1]),"ID and counts")
        const loss=[opt,base,fixed].map(rule=>{
          const r=rows.filter(z=>+z.unit===i&&z.rule===rule)
          demand(r.length===calls.length&&r.every((z,k)=>+z.outer===h&&z.row===calls[k].row&&z.label===calls[k].label&&+z.prob>=0&&+z.prob<=1),"paired predictions")
          return avg(r.map(z=>2*(+z.prob-z.label)**2))
        })
        const delta=loss[0]-loss[1]
        units.push({task,layout,unit:i,id,outer:h,class0:c[0],class1:c[1],optimized:loss[0],group:loss[1],delta,fixed:loss[2],win:+(delta<0)})
        return {id,h,c,delta,control:loss[2]}
      })
      demand(new Set(meta.map(z=>z.id)).size===N,"IDs")
      const panels=[0,1,2,3].map(h=>{
        const held=mask(U.filter(i=>meta[i].h===h)), dev=U.filter(i=>meta[i].h!==h)
        const carrier=[0,1].map(j=>mask(dev.filter(i=>meta[i].c[j]>0)))
        const check=[opt,base].map(rule=>{
          const f=design.filter(z=>+z.outer===h&&z.rule===rule)
          demand(f.length===dev.length&&mask(f.map(z=>+z.unit))===mask(dev),"saved complement")
          return [0,1,2].flatMap(k=>carrier.map(c=>c&mask(f.filter(z=>+z.fold!==k).map(z=>+z.unit))))
        })
        return {held,carrier,check}
      })
      function gate(b){
        let a=true,g=true,f=true
        for(const {held,carrier,check} of panels)if(held&b){
          a&&=check[0].every(z=>(z&b)!==0)
          g&&=check[1].every(z=>(z&b)!==0)
          f&&=carrier.every(z=>counts(z&b)>=3)
        }
        return [true,a,g,a&&g,f]
      }
      const avail=bySize.map(list=>list.map(gate))
      for(const j of [0,1,2,4]){
        const valid=controls.reduce((s,c,k)=>s+c*BigInt(avail[k+1].filter(v=>v[j]).length),0n)
        const denom=BigInt(N)**BigInt(N)
        if(!j)demand(valid===denom,"all draws")
        else if(j===4){
          const q=rebuild.find(z=>z.task===task&&z.mode==='rebuild'&&z.rule===opt)
          demand(Math.abs(Number(valid)/Number(denom)-Number(q['rep'+layout]))<1e-12,"rebuild")
        }else{
          const q=old.find(z=>z.task===task&&+z.rep===layout&&z.rule===(j===1?opt:base))
          demand(BigInt(q.numerator)===valid&&BigInt(q.denominator)===denom,"preserved")
        }
        audit.push({task,layout,gate:gates[j],numerator:String(valid),denominator:String(denom),verified:1})
      }
      const delta=meta.map(x=>x.delta), K=delta.filter(x=>x<0).length
      for(let m=3;m<N;m++){
        const all=bySize[m]
        demand(all.length===C(N,m),"combinations")
        const subsets=all.map(b=>U.filter(i=>b&(1<<i)))
        for(let j=0;j<gates.length;j++){
          const group=subsets.filter((s,k)=>avail[m][k][j])
          const d=group.length, pi=U.map(i=>ratio(group.filter(s=>s.includes(i)).length,d))
          const ok=d>0&&pi.every(x=>x>0), gate=gates[j]
          const key={task,N,m,primary:+(m===Math.ceil(2*N/3)),gate}
          if(d)demand(Math.abs(sum(pi)-m)<1e-10,"inclusion sum")
          U.forEach(i=>inclusion.push({...key,layout,unit:i,id:meta[i].id,issued:d,total:all.length,probability:pi[i]}))
          const hits=group.filter(s=>contains(N,K,m,s.filter(i=>delta[i]<0).length)).length
          if(!j)demand(20*hits>=19*d,"hypergeometric guarantee")
          for(const metric of ['delta','control']){
            const y=meta.map(x=>x[metric]), target=avg(y)
            let errors=[],ht=[],width=[],covered=0,zero=0
            for(const s of group){
              const values=s.map(i=>y[i]),u=avg(values)
              errors.push(u-target)
              const v=sum(values.map(x=>(x-u)**2))/(m-1)
              const hw=t[m-1]*Math.sqrt((1-m/N)*v/m)
              width.push(2*hw)
              if(hw<1e-14)zero++
              if(Math.abs(u-target)<=hw+1e-12)covered++
              if(ok)ht.push(sum(s.map(i=>y[i]/pi[i]))/N-target)
            }
            const bias=avg(errors),ht_bias=avg(ht)
            if(d)demand(Math.abs(dot(pi,y)/m-target-bias)<1e-11,"conditional mean")
            if(!j)demand(Math.abs(bias)<1e-11,"unfiltered bias")
            if(ok)demand(Math.abs(ht_bias)<1e-11,"HT correction")
            const rmse=a=>a.length?Math.sqrt(avg(a.map(x=>x*x))):null
            detail.push({...key,metric,layout,target,total:all.length,issued:d,covered,issue_rate:d/all.length,conditional:ratio(covered,d),joint:covered/all.length,bias,rmse:rmse(errors),mean_width:avg(width),zero,ht_issued:ht.length,ht_bias,ht_rmse:rmse(ht),wins:metric==='delta'?K:null,win_hits:metric==='delta'?hits:null,win_coverage:metric==='delta'?ratio(hits,d):null})
          }
        }
      }
    }
  }
  for(const z of detail.filter(z=>z.layout===0)){
    const {task,N,m,primary,gate,metric}=z
    const rows=detail.filter(a=>a.task===task&&a.m===m&&a.metric===metric&&a.gate===gate)
    demand(rows.length===3,"layouts")
    const total=k=>sum(rows.map(a=>a[k]))
    function weighted(k,rms=false,w='issued'){
      const v=ratio(sum(rows.map(a=>a[w]*(rms?a[k]**2:a[k]))),total(w))
      return v===null?null:rms?Math.sqrt(v):v
    }
    const D=total('issued'),A=total('total'),H=total('covered')
    pooled.push({task,N,m,primary,gate,metric,total:A,issued:D,covered:H,issue_rate:D/A,conditional:ratio(H,D),joint:H/A,bias:weighted('bias'),rmse:weighted('rmse',true),mean_width:weighted('mean_width'),zero:total('zero'),ht_issued:total('ht_issued'),ht_bias:weighted('ht_bias',false,'ht_issued'),ht_rmse:weighted('ht_rmse',true,'ht_issued'),win_hits:metric==='delta'?total('win_hits'):null,win_coverage:metric==='delta'?ratio(total('win_hits'),D):null})
  }
  for(const [name,rows] of Object.entries({units,inclusion,audit,layouts:detail,summary:pooled})){
    const names=Object.keys(rows[0])
    const data=rows.map(r=>names.map(k=>{const x=r[k];if(typeof x==='number')demand(Number.isFinite(x),"finite outputs");return x??''}).join(','))
    output['39a_'+name+'.csv']=[names.join(','),...data].join('\n')+'\n'
  }
  return output
}
const files=finite(path=>path.endsWith('.gz') ? gunzipSync(readFileSync(path)).toString('utf8') : readFileSync(path,'utf8'))
for (const [file,data] of Object.entries(files)) {
  const path='validation/tables/'+file
  if (process.argv.includes('--check')) {
    const ref=readFileSync(path,'utf8').trimEnd().split(/[\n,]/), got=data.trimEnd().split(/[\n,]/)
    if(ref.length!==got.length || ref.some((s,j)=>s!==got[j]&&(!s||!got[j]||!(Math.abs(Number(s)-Number(got[j]))<1e-12))))throw Error(file+' differs')
  } else writeFileSync(path,data)
  console.log(path,process.argv.includes('--check')?'verified':'written')
}
