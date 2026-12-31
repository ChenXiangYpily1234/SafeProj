#include <math.h>
#include <stdint.h>
void calc(int n,int k,uint16_t*w,int*y,int*idx,int*end,double*p,double*loss,double*out){
 for(int b=0;b<k;b++,w+=n,out+=14){
  double tp=0,fp=0,auc=0,ap=0,u=0,v=0,bin[4][15]={{0}};
  for(int t=0;t<n;t++){
   int i=idx[t];
   if(y[i])u+=w[i];else v+=w[i];
   if(end[t]){
    auc+=v*(tp+.5*u);tp+=u;fp+=v;
    if(u)ap+=u*tp/(tp+fp);
    u=v=0;
   }
   if(!w[t])continue;
   for(int j=0;j<4;j++){
    double q=p[4*t+j],e=q-y[t];
    int ix=(int)(q*15);
    bin[j][ix>14?14:ix]+=w[t]*e;
    out[3*j]+=w[t]*e*e;out[3*j+1]+=w[t]*loss[4*t+j];
   }
  }
  for(int j=0;j<4;j++)for(int c=0;c<15;c++)out[3*j+2]+=fabs(bin[j][c]);
  for(int j=0;j<12;j++)out[j]/=(tp+fp);
  out[12]=auc/(tp*fp);out[13]=ap/tp;
 }
}
