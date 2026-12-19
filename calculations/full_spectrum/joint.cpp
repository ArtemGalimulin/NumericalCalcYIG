// Все поля разделяют один узел каталога. У каждого свой спектр и набор линий.
#include "sampler.cpp"
#include "block.h"

void labels(Sampler &s){
    int k=s.lines.size()-1;
    if(!k)return;
    Line &l=s.lines[1+s.pick(k)];
    int z=1+s.pick(s.count[s.node]);
    if(z==l.z)return;
    Line *other=nullptr;
    for(auto &t:s.lines)if(t.z==z)other=&t;
    double d=s.mu(s.node,z)-s.mu(s.node,l.z);
    double logp=d*(l.c-(other?other->c:(s.mu(s.node,z)+s.mu(s.node,l.z))/2))/(s.tau*s.tau);
    if(!other) logp+=log(s.centerNorm[s.node*J+z-1]/s.centerNorm[s.node*J+l.z-1]);
    if(log(s.U())<logp){
        if(other)other->z=l.z;
        l.z=z;
    }
}
// Условное распределение общего узла при сохранении номеров на каждом поле.
// Первый кандидат текущий, прочие равномерны. Усечение нормали зависит от узла.
void joint_node(vector<Sampler> &v){
    auto &g=v[0];
    int best=g.node;
    double score=-INFINITY;
    for(int r=0;r<96;r++){
        int j=r?g.pick(g.m):g.node;
        double p=0;
        for(auto &s:v){
            int k=s.lines.size()-1,b=s.count[j];
            if(k>s.limit(j)){p=-INFINITY;break;}
            p+=-log(s.limit(j)+1.)-lgamma(b+1.)+lgamma(b-k+1.);
            for(int i=1;i<=k;i++){
                auto l=s.lines[i];
                if(l.z>b){p=-INFINITY;break;}
                double u=(l.c-s.mu(j,l.z))/s.tau;
                p+=-.5*u*u+log(s.centerNorm[j*J+l.z-1]);
            }
            if(!isfinite(p))break;
        }
        // Максимум логарифма веса с независимой добавкой Гумбеля.
        p-=log(-log(g.U()));
        if(p>score){best=j;score=p;}
    }
    for(auto &s:v){s.changes+=(best!=s.node);s.node=best;}
}
extern "C" void multi(int fields,const int* offsets,int m,int cap,const double *x,const double *y,
                      const double *f,double noise,double tau,int seed,int init,int burn,int steps,int thin,int block,double *out){
    vector<Sampler> v;
    for(int i=0;i<fields;i++){
        int a=offsets[i];
        v.push_back(Sampler{offsets[i+1]-a,m,cap,x+a,y+a,f+i*m*J,noise,tau,.5,mt19937_64(seed+731*i)});
        auto &s=v.back();
        s.start(0);
        s.node=v.front().node;
        for(int r=0;r<min(s.limit(s.node),init);r++){
            auto l=s.fresh(s.unused());s.amplitude(l,s.score(l));s.lines.push_back(l);
        }
    }
    for(int t=-burn;t<steps;t++){
        for(auto &s:v){
            if(t==0)s.births=s.deaths=s.changes=0;
            double u=s.U();
            if(u<.125)s.births+=s.jump(true);
            else if(u<.25)s.deaths+=s.jump(false);
            else if(u<.30)labels(s);
            else if(u<.37)s.background();
            else s.update(s.pick(s.lines.size()));
        }
        if(block && (t+1)%200==0)block_move(v);
        else if((t+1)%100==0)joint_node(v);
        if(t>=0&&(t+1)%thin==0){
            for(auto &s:v){s.record(out);out+=8+4*(cap+1);}
        }
    }
}
