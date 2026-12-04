const fs=require('fs');
const src=fs.readFileSync(require('path').join(__dirname,'..','..','src','main.js'),'utf8');
const GRID=10,PADDLE_ROW=8,PADDLE_W=2,BRICK_ROWS=[1,2,3];function blip(){}function gameOverSound(){}function clearSound(){}
eval(src.slice(src.indexOf('// ---------- model'),src.indexOf('// ---------- sound')).replace("let W = null","var W = null").replace("const env =","var env ="));
W=JSON.parse(fs.readFileSync(process.argv[2]));
let res=[];
for(let c=2;c<=6;c++)for(const vc of[-1,1]){resetEnv();env.ball.c=c;env.ball.vc=vc;let ev;
 while(!env.over){const p=softmax(Array.from(forward(observation())));ev=stepEnv(p.indexOf(Math.max(...p)));}
 res.push(`${c}/${vc}:${env.step}${env.bricks.size?'X':'C'}`);}
let n=0,lost20=0,clr=0;for(let i=0;i<2000;i++){resetEnv();while(!env.over){const p=softmax(Array.from(forward(observation())));stepEnv(sample(p));}n++;if(env.bricks.size)lost20+=env.step<20;else clr++;}
console.log('greedy',res.join(' '),'| sampled(Math.random) lost<20:',lost20,'/',n,'cleared',clr);
