// Run from repository root with Node.js, no packages required.
import {readFileSync, mkdirSync, writeFileSync, existsSync} from 'node:fs';

// Freeze v1 to the two published inventories. Fail on a schema change that needs CSV quoting.
function build(it, uk) {
  const tracks = [], knownPaths = new Set(), byHash = new Map(), counts = {};
  for (const [archive, data, expected] of [['IT', it, 4147], ['UK', uk, 361]]) {
    if (data.includes('"')) throw Error('Quoted input requires a full CSV reader');
    const rows = data.trimEnd().split(/\r?\n/);
    const header = rows.shift().split(',');
    const f = header.indexOf('file'), h = header.indexOf('sha256');
    if (rows.length !== expected || Math.min(f,h) < 0) throw Error('Unexpected inventory ' + archive);
    const hashes = new Set();
    for (const row of rows) {
      const cells = row.split(',');
      const path = cells[f], sha256 = cells[h], key = archive + '/' + path;
      if (cells.length !== header.length || !path || !/^[a-f0-9]{64}$/.test(sha256) ||
          knownPaths.has(key) || !/\.wav$/i.test(path) || /^[=+@\-/]/.test(path) ||
          path.includes('\\') || path.split('/').includes('..')) throw Error('Check row for ' + key);
      knownPaths.add(key);
      hashes.add(sha256);
      byHash.set(sha256, (byHash.get(sha256) || 0) + 1);
      tracks.push({path, archive, sha256});
    }
    counts[archive] = {paths: rows.length, unique: hashes.size};
  }
  // Full digest order gives a fixed, pseudorandom presentation independent of input order.
  const ids = new Map([...byHash.keys()].sort().map((hash, i) =>
    [hash, 'B' + String(i+1).padStart(4, '0')]));
  const names = ['blind_id','reviewer','start_s','end_s','call_presence','usable_background','notes'];
  const blank = [...ids.values()].map(id => id + ','.repeat(names.length - 1));
  const worklist = [names.join(','), ...blank].join('\n') + '\n';
  const manifest = ['path,archive,sha256,blind_id',
    ...tracks.map(t => [t.path, t.archive, t.sha256, ids.get(t.sha256)].join(','))
  ].join('\n') + '\n';
  const summary = {counts, unique: ids.size, crossArchive: counts.IT.unique + counts.UK.unique - ids.size,
    repeatedHashes: [...byHash.values()].filter(n => n>1).length,
    redundantPaths: tracks.length - ids.size, maxMultiplicity: Math.max(...byHash.values())};
  return {manifest, worklist, summary};
}

const output = build(readFileSync('results/IT_groups.csv','utf8'), readFileSync('results/UK_calls.csv','utf8'));
const folder = 'validation/screening/';
mkdirSync(folder, {recursive:true});
for (const [file, content] of [['manifest.csv',output.manifest],['worklist.csv',output.worklist]]) {
  const path = folder + file;
  if (!existsSync(path)) writeFileSync(path,content,{flag:'wx'});
  else if (readFileSync(path, 'utf8').replace(/\r\n/g,'\n') !== content)
    throw Error('Existing file differs, refusing to overwrite ' + path);
}
console.log(JSON.stringify(output.summary,null,2));
