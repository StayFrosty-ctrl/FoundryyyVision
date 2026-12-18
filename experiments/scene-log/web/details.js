// Candidate visible shapes only. Color and outline cannot determine material.
function smallItems(pixels,w,h,boxes){
 const seen=new Uint8Array(w*h),queue=new Int32Array(w*h)
 const items=[]
 const white=i=>pixels[4*i]>230&&pixels[4*i+1]>230&&pixels[4*i+2]>230
 for(const p of boxes){
  if(p.label!=='person')continue
  const height=(p.y2-p.y)*h
  if(height<38)continue
  const x0=Math.max(0,Math.floor(p.x*w-height*.18)),x1=Math.min(w,Math.ceil(p.x2*w+height*.18))
  const y0=Math.floor(p.y*h+height*.33),y1=Math.min(h,Math.ceil(p.y*h+height*.78))
  for(let y=y0;y<y1;y++)for(let x=x0;x<x1;x++){
   const pos=y*w+x
   if(seen[pos]||!white(pos))continue
   let n=1,sx=0,sy=0,xx=0,yy=0,xy=0,left=w,right=0,top=h,bottom=0
   queue[0]=pos;seen[pos]=1
   for(let j=0;j<n;j++){
    const i=queue[j],u=i%w,v=Math.floor(i/w)
    sx+=u;sy+=v;xx+=u*u;yy+=v*v;xy+=u*v
    left=Math.min(left,u);right=Math.max(right,u);top=Math.min(top,v);bottom=Math.max(bottom,v)
    for(let a=Math.max(0,v-1);a<=Math.min(h-1,v+1);a++)
     for(let b=Math.max(0,u-1);b<=Math.min(w-1,u+1);b++){
      const k=a*w+b
      if(!seen[k]&&white(k)){queue[n++]=k;seen[k]=1}
     }
   }
   const u=sx/n,v=sy/n,span=Math.max(right-left+1,bottom-top+1)
   if(n<9||n<height*height*.001||span<height*.067||span>height*.33||u<x0||u>x1||v<y0||v>y1)continue
   const a=xx/n-u*u,b=yy/n-v*v,c=xy/n-u*v
   const d=Math.hypot(a-b,2*c),thin=(a+b+d)/Math.max(.15,a+b-d)>5
   if(!thin&&(n<height*height*.006||n<.44*(right-left+1)*(bottom-top+1)))continue
   let contrast=0,total=0
   for(let r=Math.max(0,top-3);r<=Math.min(h-1,bottom+3);r++)
    for(let c=Math.max(0,left-3);c<=Math.min(w-1,right+3);c++){
     if(white(r*w+c))continue
     if(pixels[(r*w+c)*4+1]<105)contrast++
     total++
    }
   if(contrast<total*(thin ? .30 : .1)||!total)continue
   items.push({shape:thin?'narrow':'broad',x:u/w,y:v/h,scale:height/h})
  }
 }
 return items
}
function repeatedItems(frames){
 const hits=[]
 let active=[]
 for(const s of frames){
  active=s.cut?[]:active.filter(r=>s.t-r.end<=1.1)
  for(const item of s.items||[]){
   const prior=active.find(r=>r.shape===item.shape&&s.t>r.end&&s.t-r.end<=1.1&&
     Math.hypot(item.x-r.x,item.y-r.y)<.025+(s.t-r.end)*.18)
   if(prior){
    prior.n++;prior.end=s.t;prior.x=item.x;prior.y=item.y
   }else {const r={...item,originX:item.x,originY:item.y,n:1,start:s.t,end:s.t};hits.push(r);active.push(r)}
  }
 }
 return hits.filter(r=>r.n>=2&&r.end-r.start>=.3).map(r=>({...r,t:(r.start+r.end)/2}))
}
if(typeof module!=='undefined')module.exports={smallItems,repeatedItems}
