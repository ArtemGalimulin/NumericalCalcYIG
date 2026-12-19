// Сумма весов различных назначений и первых моментов. Пропущенная линия имеет вес 1.
#include <cmath>
#include <algorithm>
#include <cstdint>
struct Sum {
  int ids[9][40],len[9]={},path[9];
  double val[9][40], *result, *prior;
  void visit(int j,int k,uint64_t used,double w){
    if(j==9){
      double mass=prior[k]*w;
      result[0]+=mass;
      for(int l=0;l<k;l++)result[path[l]+1]+=mass;
      return;
    }
    visit(j+1,k,used,w);
    for(int t=0;t<len[j];t++){
      int z=ids[j][t]; uint64_t bit=uint64_t(1)<<z;
      if(!(used&bit)){
        path[k]=40*j+z;
        visit(j+1,k+1,used|bit,w*val[j][t]);
      }
    }
  }
};
extern "C" void compute(int n,double *logw,double *prior,double *out){
  for(int i=0;i<n;i++){
    Sum s;
    s.result=out+i*361;s.prior=prior;
    for(int j=0;j<9;j++)for(int z=0;z<40;z++){
      double w=logw[i*360+40*j+z];
      if(w > -32){
        int l=s.len[j]++;
        s.ids[j][l]=z;s.val[j][l]=std::exp(w);
      }
    }
    s.visit(0,0,0,1.);
  }
}

extern "C" void scores(int n,double *d,double *offset,double *wh,double *alt,double *w){
  for(int i=0;i<n;i++)for(int j=0;j<9;j++)for(int z=0;z<40;z++){
    double value=alt[j];
    for(int h=0;h<30;h++){
      if(wh[(j*30+h)*30+h]==0) continue;
      double r=0;
      for(int l=0;l<=h;l++)r+=wh[(j*30+h)*30+l]*(d[(i*30+l)*40+z]-offset[j*30+l]);
      value-=0.5*r*r;
      if(value < -32)break;
    }
    w[(i*9+j)*40+z]=value;
  }
}
