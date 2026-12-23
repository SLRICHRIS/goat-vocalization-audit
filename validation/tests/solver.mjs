// A separate linear-system solver and stricter stopping rule.
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {createHash} from 'node:crypto'
import {enumerate,parse,SOURCES} from '../src/external.mjs'
function solve(A,g){
    const a=A.map((r,i)=>[...r.map((v,j)=>j<=i?v:A[j][i]),g[i]]),n=g.length
    for(let j=0;j<n;j++){
      let k=j
      for(let i=j+1;i<n;i++)if(Math.abs(a[i][j])>Math.abs(a[k][j]))k=i
      ;[a[j],a[k]]=[a[k],a[j]]
      const v=a[j][j]
      for(let h=j;h<=n;h++)a[j][h]/=v
      for(let i=0;i<n;i++)if(i!==j){
        const m=a[i][j]
        for(let h=j;h<=n;h++)a[i][h]-=m*a[j][h]
      }
    }
    return a.map(v=>v[n])
  }
const dir=process.argv[2]
if(!dir)throw Error('Pass the directory containing the three pinned input files')
const raw={}
for(const [panel,[,sha]] of Object.entries(SOURCES)){
  const bytes=readFileSync(join(dir,panel+'.csv'))
  if(createHash('sha256').update(bytes).digest('hex')!==sha)throw Error(panel+' hash mismatch')
  raw[panel]=bytes.toString('utf8')
}
const src=readFileSync('validation/src/predict.mjs','utf8')
const core=src.slice(src.indexOf('function predict('),src.indexOf('const {values}=parseArgs'))
const start=core.indexOf('function solve('),end=core.indexOf('  const dot=',start)
if(start<0||end<=start||!core.includes('err<1e-7'))throw Error('Solver API changed')
const revised=(core.slice(0,start)+core.slice(end)).replace('err<1e-7','err<1e-8')
const replay=new Function('solve','return ('+revised+')')(solve)
const {output,fits,maxgrad}=replay(raw,enumerate,parse)
for(const [name,value] of Object.entries(output)){
  const a=readFileSync(join('validation','tables',name),'utf8').trim().split(/[\n,]/),b=value.trim().split(/[\n,]/)
  if(a.length!==b.length)throw Error(name+' wrong shape')
  const delta=Math.max(...a.map((x,i)=>x===b[i]?0:(!x||!b[i]?Infinity:Math.abs(+x-Number(b[i])))))
  if(!(delta<1e-8))throw Error('Solver mismatch '+name)
  console.log(name,delta)
}
console.log({fits,maxgrad})
