// Phase 41. No package dependencies. Node >=20, run from repository root.
// The core also runs independently in V8. Exact ratios use BigInt.
const PANELS = ["voice", "epil", "rings"];
const sum = xs => xs.reduce((a, b) => a + b, 0);
const sumB = xs => xs.reduce((a, b) => a + b, 0n);
const min = xs => xs.reduce((a,b) => a < b ? a : b);
const max = xs => xs.reduce((a,b) => a > b ? a : b);
function ratio(a,b) {
  // Round at 18 decimal places before exporting a JS number.
  if (a < 0n) return -ratio(-a,b);
  return Number((2n*a*10n**18n+b)/(2n*b))/1e18;
}
function ensure(test, message = "Assertion failed") {
  if (!test) throw Error(message);
}
const factorial = n => n < 2 ? 1n : BigInt(n) * factorial(n-1);

function parse(panel, raw) {
  // These pinned inputs have only unquoted numeric and alphanumeric cells.
  const [header, ...rows] = raw.trimEnd().split(/\r?\n/);
  const fields = header.split(",");
  const ids = new Map();
  for (const row of rows) {
    const cells = row.split(",");
    if (cells.length !== fields.length) throw Error("Malformed input");
    const r = Object.fromEntries(fields.map((f, i) => [f, cells[i]]));
    const id = panel === "voice" ? r.name.slice(0, r.name.lastIndexOf("_"))
             : Number(panel === "epil" ? r.subject : r.mission);
    const c = ids.get(id) ?? [0, 0];
    if (panel === "rings") {
      if (ids.has(id)) throw Error("Duplicate mission");
      ids.set(id, [+r.undamaged, +r.damaged]);
    } else {
      c[panel === "voice" ? +r.status : Number(+r.y === 0)]++;
      ids.set(id, c);
    }
  }
  return [...ids.keys()].sort((a, b) => a === b ? 0 : a < b ? -1 : 1).map(k => ids.get(k));
}

function byType([a, b]) {
  return a === 0 ? 1 : b === 0 ? 0 : 2;
}

// Same binary occupancy identity as partitions/src/assignment.py.
function count(table, n) {
  const pow = x => BigInt(x) ** BigInt(n);
  const m = BigInt(table.length - 1);
  const a = sum(table.map(r => r[0]));
  const b = sum(table.map(r => r[1]));
  const total = a + b + sum(table.map(r => r[2]));
  const bad0 = sumB(table.map(([x,,z]) => pow(b+x+z))) - m*pow(b);
  const bad1 = sumB(table.map(([,y,z]) => pow(a+y+z))) - m*pow(a);
  let both = 0n;
  for (const [i, [x,y,z]] of table.entries()) {
    both += pow(x+y+z) - m*(pow(x)+pow(y));
    for (let j=0; j<table.length; j++) if (i!==j) both += pow(x+table[j][1]);
  }
  const good = pow(total) - bad0 - bad1 + both;
  ensure(good >= 0n && good <= pow(total));
  return good;
}

// Independent inclusion-exclusion over the six training-fold requirements.
// A group satisfies both labels or just one for every fold except its own.
function verify(table, n) {
  const units = [];
  for (const [f,row] of table.entries()) {
    for (let t=0; t<3; t++) if (row[t]) {
      let mask = 0;
      for (let h=0; h<3; h++) if (h!==f) mask |= (t===2 ? 3 : 1 << t) << (2*h);
      units.push([mask, row[t]]);
    }
  }
  let total = 0n;
  for (let absent=0; absent<64; absent++) {
    let eligible = 0;
    for (const [mask,k] of units) if (!(mask & absent)) eligible += k;
    let sign = 1n;
    for (let bits=absent; bits; bits &= bits-1) sign = -sign;
    total += sign * BigInt(eligible) ** BigInt(n);
  }
  return total;
}

function support(table, n) {
  const checked = () => {
    const exact = count(table, n);
    if (table.length===3) ensure(exact===verify(table,n), "Independent verification failed");
    return exact;
  };
  const good = checked();
  let worst = BigInt(n-1)**BigInt(n);
  for (const row of table) for (let j=0; j<3; j++) if (row[j]) {
    row[j]--;
    worst = min([worst, checked()]);
    row[j]++;
  }
  const carriers = [0,1].map(c=>table.map(row=>row[c]+row[2]));
  const low = min(carriers.map(v => sum(v)-max(v)));
  return {good, worst, low};
}

// Enumerate integer allocations of every distinct observed (count0,count1)
// pair. A row represents product_t m_t! / product_{t,k} m_tk! labeled layouts.
function enumerate(counts) {
  const n = counts.length;
  const widths = [0,1,2].map(i=>Math.floor((n+i)/3));
  const profiles = [];
  for (const [a,b] of counts) {
    const found = profiles.find(q=>q.a===a && q.b===b);
    if (found) found.size++;
    else profiles.push({a,b,size:1});
  }
  profiles.sort((x,y)=>x.size-y.size || x.a-y.a || x.b-y.b);
  const totals = [0,1].map(c=>sum(counts.map(r=>r[c])));
  const [A,B] = totals;
  const cache = new Map();
  const layouts = [];
  const allocations = [];
  function visit(i, left, weight) {
    if (i===profiles.length) {
      ensure(sum(left)===0);
      const table = widths.map(()=>[0,0,0]);
      const loads = widths.map(()=>[0,0]);
      profiles.forEach(({a,b},j)=>{
        allocations[j].forEach((v,h)=>{
          table[h][byType([a,b])] += v;
          loads[h][0] += a*v;
          loads[h][1] += b*v;
        });
      });
      const key = table.map(row=>row.join("_")).sort().join("|");
      if (!cache.has(key)) cache.set(key, support(table,n));
      const cost = sum(loads.map(([a,b])=>Math.abs(3*a-A)*B + Math.abs(3*b-B)*A));
      const mixed = loads.every(([a,b])=>a>0 && b>0);
      const split = allocations.map(v=>v.join(" ")).join("|");
      layouts.push({...cache.get(key), weight, mixed, cost, split});
      return;
    }
    const m = profiles[i].size;
    for (let x=Math.max(0,m-left[1]-left[2]);x<=Math.min(left[0],m);x++) {
      for (let y=Math.max(0,m-x-left[2]);y<=Math.min(left[1],m-x);y++) {
        const z = m-x-y;
        const v = [x,y,z];
        allocations.push(v);
        visit(i+1, left.map((u,h)=>u-v[h]),
              weight*(factorial(m)/(factorial(x)*factorial(y)*factorial(z))));
        allocations.pop();
      }
    }
  }
  visit(0,widths,1n);
  ensure(sumB(layouts.map(q=>q.weight)) === factorial(n)/widths.reduce((x,w)=>x*factorial(w),1n),
         "Multiplicity checksum failed");
  return {profiles,widths,layouts,scale:12*A*B};
}

function lv(counts) {
  const table = counts.map(row=>[0,1,2].map(t=>Number(t===byType(row))));
  return support(table,counts.length);
}
function csv(rows) {
  const keys = Object.keys(rows[0]);
  return [keys.join(","), ...rows.map(row=>keys.map(k=>{
    const s=String(row[k]);
    ensure(!/[",\n]/.test(s));
    return s;
  }).join(","))].join("\n")+"\n";
}

function analyze(panels) {
  const units=[], summary=[], exact=[], frontier=[], strata=[];
  for (const panel of PANELS) {
    const counts = panels[panel];
    const n = counts.length;
    counts.forEach(([class0,class1],unit)=>units.push({panel,unit,class0,class1}));
    const {profiles,widths,layouts,scale} = enumerate(counts);
    const mixed = layouts.filter(z=>z.mixed);
    const weight = rows=>sumB(rows.map(z=>z.weight));
    const compatible = weight(mixed);
    const den = BigInt(n)**BigInt(n);
    const cond = BigInt(n-1)**BigInt(n);
    const optimal = (rows,key,fn) => {
      const target = fn(rows.map(z=>z[key]));
      return rows.filter(z=>z[key]===target);
    };
    const balance = optimal(mixed, "cost", min);
    const joint = optimal(mixed, "good", max);
    const robust = optimal(joint, "worst", max);
    const lex = optimal(robust, "cost", min);
    const best = lex[0].good;
    const loo = lv(counts);
    ensure(loo.good>=best);
    const full = weight(layouts);
    strata.push({panel,units:n,records:sum(counts.flat()),widths:widths.join(" "),
      profiles:profiles.map(({a,b,size})=>[a,b,size].join(" ")).join("|"),
      all_tables:layouts.length,mixed_tables:mixed.length,all_layouts:full,mixed_layouts:compatible,
      p_mixed:ratio(compatible, full),cost_scale:scale});
    const rules = {
      Uniform: layouts, Shuffled: mixed, BalanceExact: balance, Joint: joint,
      Robust: robust, OptimizedExact: lex,
      LeaveOneOut:[{...loo, weight:1n}],
    };
    for (const [rule, pool] of Object.entries(rules)) {
      const w = weight(pool);
      const avg = key=>sumB(pool.map(z=>z.weight*BigInt(z[key])));
      const hits = weight(pool.filter(z=>z.good===best));
      const good = avg("good");
      const isLOO = rule==="LeaveOneOut";
      summary.push({panel,rule,patterns:pool.length,layouts:w,
        mean:ratio(good,w*den),minimum:ratio(min(pool.map(z=>z.good)),den),
        maximum:ratio(max(pool.map(z=>z.good)),den),mean_difference:ratio(best*w-good,w*den),
        mean_worst_absent:ratio(avg("worst"),w*cond),
        mean_imbalance:isLOO?"":ratio(avg("cost"),w*BigInt(scale)),
        fewest_carriers:min(pool.map(z=>z.low)),p_joint_optimum:ratio(hits,w),
        required_fits:isLOO?n:3});
      exact.push({panel,rule,success_numerator:good,denominator:w*den,
        worst_numerator:avg("worst"),absent_denominator:w*cond,
        joint_optimal_layouts:hits,total_layouts:w});
    }
    // Every non-dominated (load, support) pair, retaining best absence tie.
    let high = -1n;
    for (const cost of [...new Set(mixed.map(z=>z.cost))].sort((a,b)=>a-b)) {
      const tied = optimal(mixed.filter(z=>z.cost===cost),"good",max);
      const row = optimal(tied,"worst",max)[0];
      if (row.good<=high) continue;
      high = row.good;
      frontier.push({panel,cost,imbalance:cost/scale,probability:ratio(row.good,den),
        worst_absent:ratio(row.worst,cond),layouts:weight(tied),example:row.split});
    }
    ensure(high===best);
  }
  return Object.fromEntries(Object.entries({counts:units,summary,exact,frontier,strata})
    .map(([key, rows])=>["41s_"+key+".csv",csv(rows)]));
}

// Read only pinned raw bytes or the published, anonymous count matrices.
const SOURCES = {
  "voice": [
    "https://raw.githubusercontent.com/ncdingari/Datasets/cff4625651c52b459e1d7242b46394beb30f3bdb/oxford-parkinsons/parkinsons_classification_data.csv",
    "a36116c2deac07895b79ce97a2f99a1b3720ac4892995ff5c3b9ccb397ed2bc5"
  ],
  "epil": [
    "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/MASS/epil.csv",
    "6d4aded9dda1c8cd051d370ce77816264c972e773417e62cfad3d061d3083a99"
  ],
  "rings": [
    "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/openintro/orings.csv",
    "570ebe289a922685a3eed57d93b0e522968e98a9066dd5c2c4adbaebe72fbd5f"
  ]
};
async function main() {
  const {readFile,writeFile,mkdir} = await import("node:fs/promises");
  const {join} = await import("node:path");
  const {createHash} = await import("node:crypto");
  const {parseArgs} = await import("node:util");
  const {values: opts} = parseArgs({options:{
    external:{type:"string"}, download:{type:"boolean"}, check:{type:"boolean"}
  }});
  const dir = join("validation","tables");
  const panels = Object.fromEntries(PANELS.map(panel=>[panel,[]]));
  if (opts.download) {
    ensure(opts.external, "--download requires --external PATH");
    await mkdir(opts.external, {recursive:true});
  }
  if (opts.external) {
    for (const panel of PANELS) {
      const path = join(opts.external,panel+".csv");
      const [url,sha] = SOURCES[panel];
      let data, save=false;
      try {
        data=await readFile(path);
      } catch (error) {
        if (error.code!=="ENOENT" || !opts.download) throw error;
        const response = await fetch(url, {signal:AbortSignal.timeout(90000)});
        ensure(response.ok, "Download failed for "+panel);
        data = Buffer.from(await response.arrayBuffer());
        save=true;
      }
      ensure(createHash("sha256").update(data).digest("hex")===sha, "SHA-256 mismatch for "+panel);
      panels[panel]=parse(panel,data.toString("utf8"));
      if (save) await writeFile(path,data,{flag:"wx"});
    }
  } else {
    const raw = await readFile(join(dir,"41s_counts.csv"),"utf8");
    for (const row of raw.trimEnd().split(/\r?\n/).slice(1)) {
      const [panel,unit,a,b] = row.split(",");
      ensure(PANELS.includes(panel) && +unit===panels[panel].length, "Unexpected group ID");
      panels[panel].push([+a,+b]);
    }
  }
  if (!opts.check) await mkdir(dir,{recursive:true});
  for (const [name,data] of Object.entries(analyze(panels))) {
    const path=join(dir,name);
    if (opts.check) {
      ensure(await readFile(path,"utf8")===data,name+" differs");
    } else {
      await writeFile(path,data);
    }
    console.log(name, opts.check ? "verified" : "written");
  }
}
export {enumerate,parse,SOURCES}
import {pathToFileURL} from 'node:url'
if(process.argv[1] && pathToFileURL(process.argv[1]).href===import.meta.url)await main();
