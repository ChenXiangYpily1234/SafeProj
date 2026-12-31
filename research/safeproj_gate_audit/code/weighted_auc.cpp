// Weighted U statistic. Equal logits contribute one half. No artificial jitter.
#include <cstdint>
#include <cmath>
extern "C" int scoredraws(int n, int b, const uint16_t* weight, const int32_t* ix,
 const int32_t* lab, const double* z, const double* loss, double* out){
 int invalid=0;
 #pragma omp parallel for num_threads(4) schedule(static) reduction(+:invalid)
 for(int t=0; t<b; t++){
  const uint16_t* w=weight+int64_t(t)*n;
  uint64_t pos=0,neg=0,numer=0;
  double br=0;
  for(int i=0;i<n;i++) br+=loss[i]*w[i];
  int j=0;
  while(j<n){
   const double v=z[ix[j]];uint64_t a=0,c=0;
   do{
    const int id=ix[j++];
    if(lab[id])a+=w[id];else c+=w[id];
   }while(j<n && z[ix[j]]==v);
   numer+=a*(2*neg+c);pos+=a;neg+=c;
  }
  if(!pos || !neg)invalid++;
  out[t*2]=br/(pos+neg);out[t*2+1]=numer/(2.0*pos*neg);
 }
 return invalid;
}
