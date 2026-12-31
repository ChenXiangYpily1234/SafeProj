// Independent paired metric kernel for the 120-test R10 historical family.
// Unit-tested against sklearn and scalar counts in table16_check.py.
#include <cstdint>
#include <cmath>
#include <algorithm>
extern "C" int terms10(int n, int b, const uint16_t* W, const int32_t* order,
 const int32_t* y, const double* z, const double* p, const double *platt, double t, double* dst){
 int fail=0;
 #pragma omp parallel for num_threads(4) schedule(static) reduction(+:fail)
 for(int r=0;r<b;++r) {
  const auto *w=W+int64_t(r)*n;
  double bp=0,br=0,pr=0,a=0,acc[15]={0};
  int64_t total=0,pos=0,neg=0,tp=0,tn=0;
  for(int i=0;i<n;i++){
   const auto h=w[i];
   if(!h)continue;
   total+=h;
   const double u=p[i]-y[i],v=platt[i]-y[i];
   br+=h*(u*u);bp+=h*(v*v);
   acc[std::min(14,int(p[i]*15))]+=h*u;
   if(p[i]>=t)tp+=h*y[i];else tn+=h*(1-y[i]);
  }
  for(int i=0;i<n;){
   int64_t p1=0,n1=0;const double v=z[order[i]];
   do{int j=order[i++];if(y[j])p1+=w[j];else n1+=w[j];}while(i<n && z[order[i]]==v);
   a+=(pos+.5*p1)*n1;
   pos+=p1;neg+=n1;
   if(p1)pr+=(double(p1)*pos)/(pos+neg);
  }
  if(pos*neg==0 || pos+neg!=total){fail++;continue;}
  double ece=0;for(double v:acc)ece+=std::abs(v);
  const int64_t err=total-tp-tn;double *q=dst+6*r;
  q[0]=a/(pos*neg);q[1]=pr/pos;
  q[2]=double(tp)/(2*tp+err)+double(tn)/(2*tn+err);
  q[3]=br/total;q[4]=bp/total;q[5]=ece/total;
 }
 return fail;
}
