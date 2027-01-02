'use strict';
const test=require('node:test'), assert=require('node:assert');
const fs=require('node:fs'), os=require('node:os'), path=require('node:path');
const {operate}=require('./project.cjs');

test('a batch read returns readable files and reports the others',async()=>{
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'wizza-read-'));
  try{
    fs.writeFileSync(path.join(root,'ok.txt'),'hello');
    const files=[{path:'ok.txt'},{path:'absent.txt'},...Array(12).fill({path:'ok.txt'})];
    const result=await operate(root,'read_files',{files});
    assert.strictEqual(result.files.length,12);
    assert.ok(result.files.find(f=>f.path==='absent.txt').error);
    assert.strictEqual(result.skipped.length,2);
  }finally{fs.rmSync(root,{recursive:true,force:true});}
});
