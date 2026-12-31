#include <stdint.h>
static double mf(double a,double b,double c,double d){
 return (2*a+b+c?a/(2*a+b+c):0)+(2*d+b+c?d/(2*d+b+c):0);
}
void calc(int n,int k,uint16_t*w,int*y,int*idx,int*end,double*p,double*q,double t,double*out){
 for(int b=0;b<k;b++,w+=n,out+=6){
 double tp=0,fp=0,u=0,v=0,auc=0,ap=0,l=0,m=0,a=0,h=0,c=0,d=0;
 for(int j=0;j<n;j++){
 int i=idx[j],r=w[i];
 if(y[i])u+=r;else v+=r;
 if(end[j]){
 auc+=v*(tp+.5*u);tp+=u;fp+=v;if(u)ap+=u*tp/(tp+fp);u=v=0;
 }
 if(!r)continue;
 double e=p[i]-y[i],f=q[i]-y[i];l+=r*e*e;m+=r*f*f;
 if(p[i]>=.5){if(y[i])a+=r;else h+=r;}
 if(p[i]>=t){if(y[i])c+=r;else d+=r;}
 }
 out[0]=auc/(tp*fp);out[1]=ap/tp;out[2]=mf(a,h,tp-a,fp-h);out[3]=mf(c,d,tp-c,fp-d);out[4]=l/(tp+fp);out[5]=m/(tp+fp);
 }
}
