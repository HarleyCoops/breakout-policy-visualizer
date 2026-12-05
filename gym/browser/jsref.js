const fs=require('fs');
const src=fs.readFileSync(require('path').join(__dirname,'..','..','src','main.js'),'utf8');
const a=src.indexOf('// ---------- environment'), b=src.indexOf('// ---------- sound');
const GRID=10,PADDLE_ROW=8,PADDLE_W=2,BRICK_ROWS=[1,2,3];
function blip(){} function gameOverSound(){} function clearSound(){}
eval(src.slice(a,b).replace("const env =","var env ="));
// deterministic action/reset script read from stdin
const script=JSON.parse(fs.readFileSync(0,'utf8'));
const out=[];
for(const ep of script){
  resetEnv(); env.ball.c=ep.c; env.ball.vc=ep.vc;
  const tr=[];
  for(const act of ep.actions){ if(env.over)break;
    const x=observation(); let s=''; for(let i=0;i<500;i++) if(x[i]) s+=i+',';
    const ev=stepEnv(act); tr.push([s,ev,env.paddleCol,env.ball.r,env.ball.c,env.score]); }
  out.push(tr);
}
console.log(JSON.stringify(out));
