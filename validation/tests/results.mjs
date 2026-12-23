import {readFileSync} from 'node:fs'
function verify(read){
  let checks=0
  const assert=(c,k)=>{if(!c)throw Error(k);checks++}
  const eq=(v,w,eps=1e-11)=>assert(Number.isFinite(v)&&Math.abs(v-w)<eps,`${v} vs ${w}`)
  const sum=a=>a.reduce((x,y)=>x+y,0),mean=a=>sum(a)/a.length
  const data=name=>{
    const a=read(name+'.csv').trimEnd().split(/\r?\n/),k=a.shift().split(',')
    return a.map(line=>Object.fromEntries(line.split(',').map((v,j)=>[k[j],v===''?null:isNaN(+v)?v:+v])))
  }
  const units=data("39a_units"), layout=data("39a_layouts"), all=data("39a_summary")
  const gaps=data("39b_gap_excerpt"),rules=data("39b_rules_excerpt"),coverage=data("39b_coverage_excerpt")
  const uk=data("39b_uk_excerpt")
  eq(sum(all.filter(z=>z.metric==='delta'&&z.gate==='all').map(z=>z.total)),102234)
  for(const r of layout){
    const scores=units.filter(z=>r.task===z.task&&z.layout===r.layout).map(z=>z[r.metric==='control'?'fixed':'delta'])
    const t=mean(scores)
    eq(scores.length,r.N);eq(t,r.target)
    if(r.gate==='all'){
      const s2=sum(scores.map(x=>(x-t)**2))/(scores.length-1)
      eq(r.rmse**2,(1/r.m-1/r.N)*s2)
      eq(r.bias,0)
      if(r.metric==='delta')assert(r.win_coverage>=.95,'win control')
    }
    if(r.issued){
      eq(r.conditional*r.issue_rate,r.joint)
      if(r.ht_issued)eq(r.ht_bias,0)
    }
  }
  for(const g of gaps){
    const retained=rules.filter(r=>r.task===g.task&&r.mode===g.mode&&r.metric===g.metric)
    const a=retained.find(z=>z.rule==='Optimized'),b=retained.find(z=>z.rule==='GroupKFold')
    const k=g.deleted===1?'one_mean_error':'two_mean_error'
    eq(a.target-b.target,g.target,.000016)
    eq(a.target+a[k]-b.target-b[k],g.mean_refit,.000022)
    eq(g.negative+g.tie+g.positive,g.feasible)
    const s=units.filter(z=>z.task===g.task&&z.layout===0)
    eq(mean(s.map(z=>z.delta)),g.target,.0000051)
    if(g.task==='UK paired'&&g.deleted===1){
      eq(mean(uk.map(z=>z[g.mode])),g.mean_refit,.0000011)
      eq(uk.filter(z=>z[g.mode]<0).length,g.negative)
      eq(uk.filter(z=>z[g.mode]===0).length,g.tie)
      for(const u of uk)eq(mean(s.filter(z=>z.id!==u.animal_id).map(z=>z.delta)),u.frozen,.00000051)
    }
  }
  for(const c of coverage.filter(r=>r.metric==='brier')){
    const r=layout.find(z=>z.task===c.task&&z.layout===0&&z.m===z.N-1&&z.gate==='all'&&z.metric==='delta')
    eq(r.covered,c.frozen_finite_hits)
    eq(r.mean_width,c.frozen_finite_width,.0000051)
    eq(c.refit_finite_width*Math.sqrt(r.N),c.refit_ordinary_width,.00003)
  }
  const summary=data("41p_summary"),rows=data("41p_layouts"),folds=data("41p_folds")
  eq(summary.length,18);eq(rows.length,54);eq(folds.length,216)
  for(const r of rows){
    const part=folds.filter(z=>z.panel===r.panel&&z.layout===r.layout&&z.rule===r.rule)
    eq(part.length,4);eq(sum(part.map(z=>z.test)),r.N)
    eq(sum(part.map(z=>z.success)),4)
    eq(sum(part.map(z=>z.test*z.brier))/r.N,r.brier)
    for(const z of part)if(z.inner001!==null){
      const loss=[z.inner001,z.inner01,z.inner1,z.inner10]
      assert(loss[[.01,.1,1,10].indexOf(z.C)]<=Math.min(...loss)+2.1e-12,'selection')
    }
  }
  for(const z of summary){
    const r=rows.filter(w=>z.rule===w.rule&&w.panel===z.panel)
    eq(z.complete,r.length)
    for(const k of ['brier','macro_f1'])eq(z[k],mean(r.map(x=>x[k])))
  }
  for(const z of data("41p_paired")){
    const get=r=>summary.find(q=>q.panel===z.panel&&q.rule===r)
    eq(get('OptimizedExact').brier-get(z.reference).brier,z.delta_brier)
    eq(get('OptimizedExact').macro_f1-get(z.reference).macro_f1,z.delta_macro_f1)
  }
  const s=data('41s_summary')
  for(const v of s){
    const p=s.find(z=>z.panel===v.panel&&z.rule==='OptimizedExact')
    eq(p.mean-v.mean,v.mean_difference)
  }
  return checks
}
console.log(verify(file=>readFileSync('validation/tables/'+file,'utf8')), 'numerical checks passed')
