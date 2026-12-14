// The forest and summary statistics are embedded by build_demo.py.
const $ = id => document.getElementById(id);
const icon = id => '<svg aria-hidden="true"><use href="#'+id+'"/></svg>';
const num = (v,n=0) => v.toLocaleString('en-US',{minimumFractionDigits:n,maximumFractionDigits:n});
const compact = (v,n=3) => String(+v.toFixed(n));
const clamp = (v,lo,hi) => Math.min(hi,Math.max(lo,v));
const text = {
 title:['Micro-channel flow boiling','微通道流动沸腾'],
 conditions:['Operating conditions','运行工况'], reset:['Reset','重置'],
 fluid:['Working fluid','工质'],diameter:['Hydraulic diameter','水力直径'],
 state:['Saturation temperature & pressure','饱和温度与压力'],
 htc:['Predicted heat transfer coefficient','预测换热系数'],
 schematic:['Flow schematic','流动示意图'],response:['HTC response','换热系数响应曲线'],
 method:['Method & sources','方法与来源'],
 testTitle:['Model performance','模型表现'],
 testCaption:['3,285 test cases across 14 working fluids','测试集包含 14 种工质，共 3,285 条记录'],
 models:['Test set comparison','测试集对比'],importance:['Permutation importance','置换重要性'],
 importanceHint:['Increase in test MAPE after shuffling one input, in percentage points','打乱单项输入后，测试集 MAPE 增加的百分点'],
 impNote:['Heat flux and saturation pressure have the largest effects on prediction error. Correlated inputs can affect this ranking.','打乱热流密度和饱和压力后，预测误差增幅最大。输入间的相关性会影响这一排名。'],
 modelSource:['Coursework report, Table II. The local replay verified the mean, Ridge and Random Forest scores at the precision shown.','数据来自课程报告表 II。本地复算了均值基线、岭回归和随机森林，按表中精度均一致。'],
 impSource:['Local Random Forest replay. Each value averages five shuffles. The fluid indicators were shuffled as a group.','本地重训的随机森林。各项均取 5 次置换的均值，工质的独热编码列一起置换。'],
 errorsTitle:['Error by working fluid','分工质预测误差'], errorsCaption:['Random Forest on the same stratified test split','随机森林在同一分层测试集上的表现'],
 groupTitle:['Mean absolute percentage error','平均绝对百分比误差'],nTest:['Test n','样本数'],
 heat:['Heat flux','热流密度'],quality:['Vapour quality','蒸汽干度'],mass:['Mass flux','质量通量'],
 pressure:['Saturation pressure','饱和压力'],temp:['Saturation temperature','饱和温度']
};
let zh=false;
const tr=(en,cn)=>zh?cn:en;
const L=k=>text[k][+zh];
const globalTest=data.scores.RF.test;
let roots,code,values;
const features = new Float32Array(6+data.classes.length);
async function unpack(){
  const packed=$('weights').textContent.trim();
  const bytes=typeof Uint8Array.fromBase64==='function' ? Uint8Array.fromBase64(packed) : Uint8Array.from(atob(packed),s=>s.charCodeAt(0));
  const decoded=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  const buf=await new Response(decoded).arrayBuffer();
  if(buf.byteLength!==4*(data.trees+data.nodes*2)) throw Error('Invalid model length');
  roots=new Uint32Array(buf,0,data.trees);
  code=new Uint32Array(buf,4*data.trees,data.nodes);
  values=new Float32Array(buf,4*(data.trees+data.nodes),data.nodes);
  $('weights').remove();
}
// A prediction traverses all 300 trees, then averages their leaf means.
function predict(label,row){
  for(let i=0;i<6;i++)features[i]=(row[i]-data.means[i])/data.scales[i];
  features.fill(0,6);
  features[6+data.classes.indexOf(label)]=1;
  let sum=0;
  for(let t=0;t<roots.length;t++){
    let node=roots[t],op;
    while((op=code[node])!==0) node+=features[(op&255)-1]<=values[node]?1:op>>>8;
    sum+=values[node];
  }
  return sum/roots.length;
}
let page='live', label='R134a', state=0, row=[], axis=3, preset=1, selected='R290', metric='mape';
const descriptors={2:['mass','G','kg/(m²·s)',.1],3:['heat','q″','kW/m²',.1],5:['quality','x','',.001]};
const order=[3,5,2];
const current=()=>data.fluids[label];
const pretty=s=>s==='CO2'?'CO₂':s==='Water'?tr('Water','水'):s==='Ammonia'?tr('Ammonia','氨'):s;
const pressed=b=>' aria-pressed="'+!!b+'"';
function bounds(i){
  const [lo,hi]=current().bounds,scale=1/descriptors[i][3];
  return [Math.ceil(lo[i-2]*scale-1e-7)/scale,Math.floor(hi[i-2]*scale+1e-7)/scale];
}
function constrain(i,v){
  const [a,b]=bounds(i),s=1/descriptors[i][3];
  return clamp(Math.round(v*s)/s,a,b);
}
function baseline(s){
  const f=data.fluids[s], [k,g,q,d,x]=f.default;
  return [...f.states[k],+g.toFixed(1),+q.toFixed(1),d,+x.toFixed(3)];
}
function resetFluid(s){
  label=s;state=current().default[0];row=baseline(s);
  for(const i of order)row[i]=constrain(i,row[i]);
  preset=0;axis=3;
}
function goPreset(n){
  resetFluid('R134a');
  preset=n;
  if(n>=2)row[3]=80;
  if(n===3){row[5]=.90;axis=5}
  page='live';
  render();
}
function options(id,items,key){
  const select=$(id);
  select.replaceChildren(...items.map(([value,name])=>new Option(name,String(value))));
  select.value=String(key);
  select.disabled=items.length===1;
}
function title(id,s){$(id).title=s;$(id).setAttribute('aria-label',s)}
function translate(){
  document.documentElement.lang=zh?'zh-CN':'en';
  document.querySelectorAll('[data-t]').forEach(e=>e.textContent=L(e.dataset.t));
  $('lang').textContent=tr('中文','EN');
  title('fullscreen',tr('Full screen (F)','全屏 (F)'));
  title('method',L('method'));title('dismiss',tr('Close','关闭'));
  title('reset',tr('Return to the first example (R)','回到第一组工况 (R)'));
  const tabs=[['live','activity',tr('Live prediction','实时预测')],['results','bars',tr('Model results','模型对比')],['errors','drop',tr('Fluid errors','工质误差')]];
  $('nav').innerHTML=tabs.map(([p,ic,t])=>'<button data-page="'+p+'"'+pressed(p===page)+'>'+icon(ic)+t+'</button>').join('');
  $('nav').querySelectorAll('button').forEach(b=>b.onclick=()=>showPage(b.dataset.page));
  $('footLeft').textContent=page==='live'?
    tr('Random Forest with 300 trees   •   9,853 training samples   •   Local inference','随机森林，共 300 棵树   •   9,853 条训练样本   •   本地推理'):
    tr('MFE411TC   •   Stratified split by fluid   •   Seed 42   •   No external test set','MFE411TC   •   按工质分层划分   •   随机种子 42   •   未使用外部测试集');
}
function showPage(p){
  page=p; render();
  if(innerWidth<961)scrollTo(0,0);
}
function render(){
  for(const p of ['live','results','errors']) $(p).hidden=page!==p;
  translate();
  if(page==='live')setupInputs();
  if(page==='results')results();
  if(page==='errors')groups();
}
function setupInputs(){
  const f=current();
  const stages=[tr('Reference','参考工况'),tr('Higher heat flux','提高热流密度'),tr('High vapour quality','高干度')];
  $('presets').innerHTML=stages.map((s,i)=>'<button'+pressed(preset===i+1)+'><kbd>'+(i+1)+'</kbd>'+s+'</button>').join('');
  $('presets').querySelectorAll('button').forEach((b,i)=>b.onclick=()=>goPreset(i+1));
  options('fluid',Object.keys(data.fluids).sort((a,b)=>data.fluids[b].total-data.fluids[a].total).map(s=>[s,pretty(s)]),label);
  options('diam',f.diameters.map(v=>[v,compact(v)+' mm']),row[4]);
  const paired=f.states.map(([t,p],k)=>[k,num(t,2)+' K　 /　 '+num(p/1e6,4)+' MPa']);
  paired.sort((a,b)=>f.states[a[0]][0]-f.states[b[0]][0] || f.states[a[0]][1]-f.states[b[0]][1]);
  options('sat',paired,state);
  $('rangeNote').parentElement.classList.remove('error');
  $('rangeNote').textContent=f.test.n<50?
    tr('Only '+f.test.n+' test cases for '+pretty(label)+'. Check predictions experimentally.',pretty(label)+' 只有 '+f.test.n+' 个测试样本，预测结果需实验验证。'):
    tr('Each input stays within this fluid’s training range. New combinations still need validation.','单项输入限制在该工质训练范围内。新的参数组合仍需验证。');
  $('controls').innerHTML=order.map(i=>{
    const [key,sym,unit,step]=descriptors[i], [a,b]=bounds(i);
    const attr=' min="'+a+'" max="'+b+'" step="'+step+'"';
    return '<div class="control"><div class="line"><label class="fieldName" for="v'+i+'">'+L(key)+' <small>'+sym+(unit?'　'+unit:tr('　Dimensionless','　无量纲'))+'</small></label>'+
    '<input type="number" inputmode="decimal" id="v'+i+'"'+attr+' title="'+a+' – '+b+'"></div>'+
    '<input type="range" id="s'+i+'" aria-label="'+L(key)+'"'+attr+'></div>';
  }).join('');
  for(const i of order){
    const slider=$('s'+i),box=$('v'+i);
    slider.oninput=()=>modify(i,slider.valueAsNumber);
    box.onchange=()=>{
      const v=box.valueAsNumber,[a,b]=bounds(i);
      if(!Number.isFinite(v)||v<a||v>b){
        box.value=row[i];
        const units=descriptors[i][2];
        $('rangeNote').parentElement.classList.add('error');
        $('rangeNote').textContent=tr('Value unchanged. Enter '+a+' to '+b+' '+units+' for '+L(descriptors[i][0]).toLowerCase()+'.','输入未生效。'+L(descriptors[i][0])+'范围为 '+a+' 至 '+b+' '+units+'。');
      }else modify(i,v);
    };
    box.onkeydown=e=>{if(e.key==='Enter')box.blur();if(e.key==='Escape'){box.value=row[i];box.blur()}};
    box.onfocus=()=>box.select();
  }
  $('axis').innerHTML=order.map(i=>'<button data-i="'+i+'">'+L(descriptors[i][0])+'</button>').join('');
  $('axis').querySelectorAll('button').forEach(b=>b.onclick=()=>{axis=Number(b.dataset.i);update()});
  $('currentTest').innerHTML=pretty(label)+tr(' test MAPE ',' 测试 MAPE ')+num(f.test.mape,2)+'% '+icon('arrow');
  $('currentTest').onclick=()=>{selected=label;showPage('errors')};
  update();
}
function modify(i,v){
  row[i]=constrain(i,v);
  axis=i;preset=0;update();
}
function update(){
  const msg=$('rangeNote');
  if(msg.parentElement.classList.contains('error')){
    msg.textContent=msg.dataset.normal;
    msg.parentElement.classList.remove('error');
  }else msg.dataset.normal=msg.textContent;
  order.forEach(i=>{
    const s=$('s'+i);
    s.value=row[i];
    s.style.setProperty('--progress',100*(row[i]-Number(s.min))/(Number(s.max)-Number(s.min))+'%');
    $('v'+i).value=compact(row[i]);
  });
  $('presets').querySelectorAll('button').forEach((b,i)=>b.setAttribute('aria-pressed',i+1===preset));
  $('axis').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',axis===Number(b.dataset.i)));
  const p=predict(label,row);
  $('prediction').textContent=num(p);
  const ref=baseline(label);
  if(preset===3)ref[3]=80;
  const rp=predict(label,ref),diff=(p/rp-1)*100;
  const from=preset===3?tr('vs step 2','相对第 2 步'):tr('vs '+pretty(label)+' reference','相对 '+pretty(label)+' 参考工况');
  $('delta').innerHTML=row.every((v,i)=>v===ref[i])?
    tr(pretty(label)+' reference · Model estimate',pretty(label)+' 参考值 · 模型估计'):
    '<strong class="'+(diff<0?'negative':'')+'">'+(diff>0?'+':'−')+num(Math.abs(diff),1)+'%</strong> '+from+' ('+num(rp)+')';
  channel();drawPlot();
}
$('sat').onchange=()=>{state=+$('sat').value;[row[0],row[1]]=current().states[state];preset=0;update()};
$('diam').onchange=()=>{row[4]=+$('diam').value;preset=0;update()};
$('fluid').onchange=()=>{resetFluid($('fluid').value);setupInputs()};
$('reset').onclick=()=>goPreset(1);
$('lang').onclick=()=>{zh=!zh;render()};


// The animated channel is a schematic. Its symbols have no calibrated physical scale.
let drawingKey='';
function channel(){
  const quality=Math.round(row[5]*20),speed=Math.round(row[2]/50),heat=Math.round(row[3]/8);
  const key=[quality,speed,heat].join('-');
  if(drawingKey===key)return;
  drawingKey=key;
  const host=$('bubbles');
  host.style.setProperty('--speed',Math.max(3.3,13-2*Math.sqrt(speed))+'s');
  if(host.dataset.quality!==String(quality)){
    const lanes=[
      [[12,50,4],[57,52,6.8],[88,46,2.2],[142,52,4],[191,48,3],[245,50,6.4],[320,53,5],[343,47,2.6]],
      [[28,68,6],[104,70,7],[166,65,3],[212,68,7.8],[278,65,4.6],[347,70,6.9]],
      [[8,89,3],[44,84,3.7],[76,91,2],[135,86,4.9],[180,89,3],[240,91,2.6],[265,84,4],[311,88,6],[356,93,2]]
    ];
    host.innerHTML=lanes.map((lane,j)=>{
      const parts=lane.map(([x,y,base])=>{
        const r=base*(.85+quality*.019),w=r*(1.12+quality*(j===1?.113:.045));
        return '<ellipse cx="'+x+'" cy="'+y+'" rx="'+w+'" ry="'+r+'" fill="url(#vapour)" stroke="#8be4df" stroke-width=".9"/>'+
        '<path d="M'+(x-w*.62)+' '+(y-r*.38)+' q'+w*.32+' '+(-r*.4)+' '+w*.65+' '+(-r*.28)+'" stroke="#c0fbf3" stroke-linecap="round" opacity=".86" fill="none"/>';
      }).join('');
      return '<g style="animation-duration:calc(var(--speed) * '+[1.22,.88,1.36][j]+')"><g transform="translate(-380 0)">'+parts+'</g>'+parts+'</g>';
    }).join('');
    host.dataset.quality=quality;
  }
  const arrows=clamp(5+heat,5,15);
  $('heat').innerHTML=Array.from({length:arrows},(_,i)=>'<path d="M'+(53+i*272/(arrows-1))+' 138v-19l-4.5 5m4.5-5 4.5 5"/>').join('');
}
let sweepKey='',samples=[],geometry;
function gridStep(x){
  const f=10**Math.floor(Math.log10(x));
  return [1,1.5,2,2.5,3,4,5,6,8,10].find(k=>k*f>=x)*f;
}
function drawPlot(){
  if(page!=='live'||!values||!row.length)return;
  const plot=$('plot'),{width:w,height:h}=$('plotBox').getBoundingClientRect();
  if(w<50||h<50)return;
  const fs=clamp(w*.019,12,17);
  plot.setAttribute('viewBox','0 0 '+w+' '+h);
  plot.style.fontSize=fs+'px';
  const [lo,hi]=bounds(axis);
  const [field,symbol,unit,step]=descriptors[axis];
  const summary=L(field)+'  '+symbol+(unit?'  ('+unit+')':'');
  plot.setAttribute('aria-label',tr('HTC response to ','换热系数响应曲线，横轴为')+L(field));
  $('sweepLabel').textContent=tr('Other inputs fixed. Select a point on the curve.','其余输入保持不变，点击曲线可改变工况。');
  // Cache the slice while its cursor moves. Each sample is a new inference.
  const key=[label,axis,...row.map((r,i)=>i===axis?null:r)].join('/');
  if(sweepKey!==key){
    const n=Math.min(240,Math.round((hi-lo)/step)),v=row.slice();
    samples=[];
    for(let j=0;j<=n;j++){
      v[axis]=constrain(axis,lo+(hi-lo)*j/n);
      samples.push([v[axis],predict(label,v)]);
    }
    sweepKey=key;
  }
  const selectedX=row[axis],selectedY=predict(label,row);
  const pts=[...samples,[selectedX,selectedY]].sort((a,b)=>a[0]-b[0]);
  const yMax=Math.max(...pts.map(p=>p[1])),yMin=Math.min(...pts.map(p=>p[1]));
  const span=Math.max(yMax-yMin,yMax*.025,1),tick=gridStep(span/(h>270?4.5:3.6));
  const bot=Math.max(0,Math.floor((yMin-span*.04)/tick)*tick);
  const top=Math.ceil((yMax+span*.05)/tick)*tick;
  const l=fs*4.18,r=w-fs*1.28,t=fs*2,b=h-fs*3.62;
  const px=x=>l+(x-lo)/(hi-lo)*(r-l);
  const py=y=>b-(y-bot)/(top-bot)*(b-t);
  geometry={l,r,lo,hi};
  function line(x1,y1,x2,y2,stroke,dash=''){
    return '<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" stroke="'+stroke+'" stroke-dasharray="'+dash+'" />';
  }
  const txt=(x,y,label,a='middle',c='')=>'<text text-anchor="'+a+'" x="'+x+'" y="'+y+'" class="'+c+'">'+label+'</text>';
  let body='<defs><linearGradient id="wash" x2="0" y2="1"><stop stop-color="#18a69a" stop-opacity=".22"/><stop offset="1" stop-color="#18a69a" stop-opacity=".02"/></linearGradient></defs>';
  body+=txt(0,fs*1.04,'HTC   W/(m²·K)','start');
  for(let y=bot;y<=top+.01*tick;y+=tick){
    body+=line(l,py(y),r,py(y),'#dce6eb')+txt(l-10,py(y)+fs*.34,num(y),'end');
  }
  const spacing=gridStep((hi-lo)/(w>540?5.6:4.8));
  body+=line(l,b,l,b+5,'#c3d4dd')+txt(l,b+fs*1.5,compact(lo));
  for(let x=Math.ceil(lo/spacing)*spacing;x<=hi+1e-8;x+=spacing){
    if(px(x)-l<fs*3.55)continue;
    body+=line(px(x),b,px(x),b+5,'#c3d4dd')+txt(px(x),b+fs*1.5,compact(x));
  }
  body+=txt((l+r)/2,h-1,summary);
  const path=pts.map(([x,y],j)=>(j?'L':'M')+px(x).toFixed(2)+' '+py(y).toFixed(2)).join(' ');
  body+='<path d="'+path+' L'+r+' '+b+' H'+l+'Z" fill="url(#wash)"/><path d="'+path+'" fill="none" stroke="#00837b" stroke-linejoin="round" stroke-linecap="round" stroke-width="2.8"/>';
  const cx=px(selectedX),cy=py(selectedY);
  const labelText=symbol+' = '+compact(selectedX);
  const tw=Math.max(fs*5.4,fs*(labelText.length*.58+1.6)),th=2*fs;
  const tx=clamp(cx-tw/2,l,r-tw);
  const local=pts.filter(p=>px(p[0])>=tx-3&&px(p[0])<=tx+tw+3).map(p=>py(p[1]));
  const above=Math.min(...local)-th-fs*.72,below=Math.max(...local)+fs*.72;
  const ty=above>=t-5?above:Math.min(b-th,below);
  body+=line(cx,cy,cx,b,'#c66b22','4 4')+
    '<circle cx="'+cx+'" cy="'+cy+'" r="11" fill="#ea8a32" opacity=".22"/><circle cx="'+cx+'" cy="'+cy+'" r="6.4" fill="#ed8a2e" stroke="white" stroke-width="2.6"/>'+
    '<rect x="'+tx+'" y="'+ty+'" width="'+tw+'" height="'+th+'" fill="#17394e" rx="6"/>'+txt(tx+tw/2,ty+fs*1.34,labelText,'middle','tip');
  plot.innerHTML=body;
}
function pick(e){
  if(page!=='live'||!geometry)return;
  const {l,r,lo,hi}=geometry;
  const fraction=clamp((e.clientX-$('plot').getBoundingClientRect().left-l)/(r-l),0,1);
  modify(axis,lo+fraction*(hi-lo));
}
$('plot').onpointerdown=e=>{if(e.button===0){$('plot').setPointerCapture(e.pointerId);pick(e)}};
$('plot').onpointermove=e=>{if($('plot').hasPointerCapture(e.pointerId))pick(e)};
new ResizeObserver(()=>drawPlot()).observe($('plotBox'));


// Transcribed from the supplied coursework report, Table II. HGB and MLP
// remain report-only entries. The replay does not refit those two models.
const table=[
  ['Mean baseline','均值基线',88.84,6732.6,5051.2,0,33.2],
  ['Ridge regression','岭回归',37.48,3975.7,2657.8,.651,64.5],
  ['Random Forest','随机森林',9.04,1590.1,777.9,.944,95.5],
  ['Hist. Gradient Boosting','直方图梯度提升',11.36,1572.1,885.0,.945,94.1],
  ['Neural network (MLP)','多层感知机 (MLP)',12.06,1623.6,942.6,.942,92.7]
];
const metrics={
 mape:['MAPE',2,2,'%',false],rmse:['RMSE',3,1,'',false],mae:['MAE',4,1,'',false],r2:['R²',5,3,'',true],hit:['±30%',6,1,'%',true]
};
function rank(name,value,width,best){
  return '<div class="'+(best?'win':'')+'"><div class="line"><span>'+name+'</span><b>'+value+'</b></div><div class="track"><i style="width:'+width+'%"></i></div></div>';
}
function results(){
  options('metric',Object.entries(metrics).map(([k,v])=>[k,v[0]]),metric);
  title('metric',tr('Comparison metric','对比指标'));
  const [,idx,dec,unit,higher]=metrics[metric],scores=table.map(r=>r[idx]),high=Math.max(...scores);
  const best=higher?high:Math.min(...scores);
  const notes={
    mape:[tr('Mean absolute percentage error','平均绝对百分比误差'),tr('Random Forest has the lowest MAPE at 9.04%. Ridge reaches 37.48% on the same test set.','随机森林的 MAPE 最低，为 9.04%。岭回归在同一测试集上为 37.48%。')],
    rmse:[tr('Root mean squared error in W/(m²·K)','均方根误差，单位 W/(m²·K)'),tr('Histogram gradient boosting has the lowest RMSE. This metric gives greater weight to large absolute errors.','直方图梯度提升的 RMSE 最低。这个指标对较大的绝对误差更为敏感。')],
    mae:[tr('Mean absolute error in W/(m²·K)','平均绝对误差，单位 W/(m²·K)'),tr('Random Forest has the smallest average absolute error at 777.9 W/(m²·K).','随机森林的平均绝对误差最低，为 777.9 W/(m²·K)。')],
    r2:[tr('Coefficient of determination','决定系数'),tr('Histogram gradient boosting leads by 0.001 over Random Forest at the reported precision.','按报告精度，直方图梯度提升的 R² 比随机森林高 0.001。')],
    hit:[tr('Share within ±30% of measured HTC','相对误差在 ±30% 以内的占比'),tr('95.5% of Random Forest test predictions fall within ±30% of the measured value. This is an aggregate result.','随机森林有 95.5% 的测试预测落在实测值的 ±30% 范围内。该比例是测试集的汇总结果。')]
  };
  $('metricHint').textContent=notes[metric][0]+(higher?tr(' · Higher is better',' · 越高越好'):tr(' · Lower is better',' · 越低越好'));
  $('metricNote').textContent=notes[metric][1];
  $('modelBars').innerHTML=table.map(r=>rank(r[+zh],num(r[idx],dec)+unit,100*r[idx]/(higher?(idx===5?1:100):high),r[idx]===best)).join('');
  const names=['temp','pressure','mass','heat','diameter','quality','fluid'];
  $('featBars').innerHTML=data.importance.map((v,i)=>[v,names[i]]).sort((a,b)=>b[0]-a[0]).map(([v,k],i)=>rank(L(k),'+'+num(v,2),v*100/Math.max(...data.importance),i<2)).join('');
}
$('metric').onchange=()=>{metric=$('metric').value;results()};
function groups(){
  const sorted=Object.keys(data.fluids).sort((a,b)=>data.fluids[a].test.mape-data.fluids[b].test.mape);
  $('meanLine').textContent=tr('Overall ','总体 ')+num(globalTest.mape,2)+'%';
  $('groupBars').style.setProperty('--avg',globalTest.mape*5+'%');
  $('groupBars').innerHTML=sorted.map(k=>{
    const s=data.fluids[k].test;
    return '<button class="groupRow" data-label="'+k+'"><span>'+pretty(k)+'</span><span>'+num(s.n)+'</span><span class="track"><i style="width:'+s.mape*5+'%"></i></span><b>'+num(s.mape,2)+'%</b></button>';
  }).join('');
  $('groupBars').querySelectorAll('button').forEach(b=>b.onclick=()=>{selected=b.dataset.label;detail()});
  detail();
}
function detail(){
  $('groupBars').querySelectorAll('button').forEach(b=>{
    const match=b.dataset.label===selected;
    b.classList.toggle('selected',match);b.setAttribute('aria-pressed',match);
  });
  const v=data.fluids[selected],s=v.test,gap=s.mape-globalTest.mape;
  const insight=s.n<50?
    tr('Only '+s.n+' cases contribute to this result. Check more measurements before relying on the estimate.',
       '这项结果只来自 '+s.n+' 个测试样本，需要补充实测数据再评估。'):
    tr('This split includes familiar sources. Check the model on independent experiments before using it for design.',
       '此划分包含训练时见过的来源，用于设计前仍需独立实验验证。');
  const list=[[tr('Training samples','训练样本'),num(v.training)],[tr('Test samples','测试样本'),num(s.n)],['RMSE  W/(m²·K)',num(s.rmse,1)],['R²',num(s.r2,3)],[tr('Within ±30%','误差在 ±30% 内'),num(s.hit,1)+'%']];
  $('groupInfo').innerHTML='<h2>'+pretty(selected)+'</h2><div><div class="caption">'+tr('Test MAPE','测试集 MAPE')+'</div><div class="lead '+(gap>0?'warn':'')+'">'+num(s.mape,2)+'%</div><span>'+
    tr(num(Math.abs(gap),2)+' percentage points '+(gap>0?'above':'below')+' overall','比总体'+(gap>0?'高':'低')+num(Math.abs(gap),2)+' 个百分点')+'</span></div><div>'+
    list.map(([k,v])=>'<div class="line"><span>'+k+'</span><b>'+v+'</b></div>').join('')+'</div><div class="explain">'+insight+'</div>'+
    '<button class="primary" id="tryFluid">'+tr('Predict with '+pretty(selected),'用 '+pretty(selected)+' 预测')+icon('arrow')+'</button>';
  $('tryFluid').onclick=()=>{resetFluid(selected);showPage('live')};
}
function explain(){
  const copy=[
    [tr('Model and data','模型与数据'),tr('This local replay used the All_Data sheet in boiling_data.xlsx. Removing 18 exact duplicates left 16,422 records and 14 fluid labels. A split stratified by fluid gave 9,853 training, 3,284 validation and 3,285 test cases. Training data determined scaling and one-hot encoding.','使用 boiling_data.xlsx 的 All_Data 主表，去掉 18 条完全重复记录，剩 16,422 条、14 种工质。按工质分层后训练、验证、测试分别为 9,853、3,284、3,285 条。标准化和独热编码仅使用训练集拟合。')],
    [tr('Reconstruction and evidence','复算与证据'),tr('The original script and fitted model were unavailable. A new Random Forest with 300 trees and at least two samples per leaf reproduces the reported test scores to their displayed precision. Those parameters were inferred by comparing aggregate results. This is a replay of the coursework split, not independent validation.','原脚本和模型未提供。对照已有汇总结果推断参数后重训了随机森林，使用 300 棵树，每个叶节点至少 2 个样本。按报告精度复现了测试指标，仅用于复算原划分，未做独立验证。')],
    [tr('How to read the prediction','如何理解预测'),tr('Each point is a model estimate for one combination of inputs. The curve samples one variable while keeping the others fixed. Paired saturation states have at least five training cases for the fluid. Bounds apply to individual inputs. The flow schematic is illustrative. A decline at high quality cannot establish dryout.','每个点是给定输入组合的模型估计。曲线一次仅改变一个变量。温压配对来自该工质至少有 5 条训练记录的状态，范围限制只适用于单项输入。流动动画是示意图，高干度下的预测下降不能单独证明干涸。')],
    [tr('Limits and sources','局限与来源'),tr('All test cases share source labels with training data. Sixteen test cases also share their seven inputs with training cases. Use independent measurements for engineering decisions. The five model scores come from the MFE411TC report, Table II. The per-fluid scores were recomputed and checked against Table III. Dataset context comes from Xia, Yang and Huang (2026), article 110893. Keep the model local for coursework use.','测试集所有来源标签都在训练集中出现过。其中 16 条测试记录的七项输入也在训练集中出现过。工程决策需要独立实测。五模型对比来自 MFE411TC 报告表 II，分工质结果已重算并核对表 III。数据库背景来自 Xia、Yang 和 Huang（2026），文章编号 110893。模型仅限本地课程展示。')],
    [tr('Keyboard controls','快捷键'),tr('1–3 select examples, 4 opens model results and 5 opens R290 errors. R resets the demo. F toggles full screen.','1 至 3 切换工况，4 打开模型对比，5 打开 R290 误差。R 重置，F 切换全屏。')]
  ];
  $('notes').innerHTML=copy.map(([h,p])=>'<h3>'+h+'</h3><p>'+p+'</p>').join('');
  $('details').showModal();
}
$('method').onclick=$('footMethod').onclick=explain;
$('dismiss').onclick=()=>$('details').close();
$('details').onclick=e=>{if(e.target===$('details')&&e.clientX<$('details').getBoundingClientRect().left)$('details').close()};
async function full(){
  try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen()}
  catch{alert(tr('Use F11 for full screen.','请用 F11 全屏显示。'))}
}
$('fullscreen').onclick=full;
document.onfullscreenchange=()=>{$('fullscreen').innerHTML=icon(document.fullscreenElement?'exit':'full')};
document.addEventListener('keydown',e=>{
  if(!roots||$('details').open||e.ctrlKey||e.altKey||e.metaKey||e.repeat||e.target.matches('input[type=number]'))return;
  const k=e.key.toLowerCase();
  if(['1','2','3'].includes(k))goPreset(+k);
  else if(k==='4'){metric='mape';showPage('results')}
  else if(k==='5'){selected='R290';showPage('errors')}
  else if(k==='r')goPreset(1);
  else if(k==='f')full();
  else return;
  e.preventDefault();
});
unpack().then(()=>{goPreset(1);$('loading').hidden=true}).catch(err=>{
  $('loading').innerHTML='<strong>HTC Lab</strong><span>Open the complete HTML file in a recent version of Chrome or Edge.<br>请用较新版本的 Chrome 或 Edge 打开完整的 HTML 文件。</span>';
  console.error(err);
});

