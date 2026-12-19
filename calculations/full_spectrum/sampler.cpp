// Положительные лоренцевы глубины. Остаток = данные минус расчёт.
#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <vector>
#include <numeric>
using namespace std;
constexpr double lo=5,hi=230, wmin=.6,wmax=6;
constexpr int J=40;
double Phi(double x){return .5*erfc(-x/sqrt(2.));}
struct Line {int z; double c,w,a;};
struct Fit {double mean,sd,logbf;};
struct Sampler{
    int n,m,cap; const double *x,*y,*f; double noise,tau,amax;
    mt19937_64 gen; normal_distribution<double> gauss;
    vector<double> res,centerNorm;
    vector<int> count;
    vector<Line> lines;
    int node=0;
    double b0=0,b1=0;
    double U(){return generate_canonical<double,53>(gen);}
    double G(){return gauss(gen);}
    int pick(int k){return int(U()*k);}
    double mu(int j,int z){return f[j*J+z-1];}
    int limit(int j){return min(cap,count[j]);}
    double density(int j,int z,double c){
        double u=(c-mu(j,z))/tau;
        return exp(-.5*u*u)*centerNorm[j*J+z-1];
    }
    void apply(Line l,double sign){
        double b=l.w*l.w, a=sign*l.a*b;
        for(int i=0;i<n;++i){double r=x[i]-l.c;res[i]+=a/(r*r+b);}
    }
    // Временно убрав линию, интегрируем её глубину по равномерному приору.
    Fit score(Line l){
        double s=0,h=0,b=l.w*l.w,A=l.z?amax:1.;
        for(int i=0;i<n;++i){
            double r=x[i]-l.c,u=b/(r*r+b);
            s+=u*u;h-=res[i]*u;
        }
        double sd=noise/sqrt(s),mean=h/s, u=mean/sd,v=(A-mean)/sd;
        // Если приор глубины намного уже условного распределения,
        // разность двух почти одинаковых вероятностей теряет точность.
        double length=A/sd;
        if(length*(abs(u)+.5*length)<.1){
            auto integrand=[&](double t){double a=length*t;return exp((u-.5*a)*a);};
            double bf=.2844444444444444*integrand(.5)
                      +.2393143352496832*(integrand(.23076534494715845)+integrand(.7692346550528415))
                      +.1184634425280945*(integrand(.046910077030668)+integrand(.953089922969332));
            return {mean,sd,log(bf)};
        }
        double logmass;
        if(min(u,v)<-26){
            double t=-min(u,v);
            auto tail=[](double t){
                return -.5*t*t-log(t)-.5*log(2*M_PI)+log(1-1/(t*t)+3/pow(t,4)-15/pow(t,6)+105/pow(t,8));
            };
            logmass=tail(t)+log(-expm1(tail(t+length)-tail(t)));
        }else logmass=log(Phi(min(u,v))-Phi(-max(u,v)));
        return {mean,sd,.5*u*u+log(sd*sqrt(2*M_PI)/A)+logmass};
    }
    // Стандартная нормаль на [a,b]. Экспоненциальное предложение в хвосте.
    double tn(double a,double b){
        if((b-a)*(1+max(abs(a),abs(b)))<1){
            double nearest=clamp(0.,a,b);
            for(;;){
                double t=a+U()*(b-a);
                if(log(U())<.5*(nearest*nearest-t*t))return t;
            }
        }
        if(b<0)return -tn(-b,-a);
        for(;;){
            double t;
            if(a>0){
                double k=.5*(a+hypot(a,2.));
                t=a-log(U())/k;
                if(log(U())>-.5*(t-k)*(t-k))continue;
            }else t=G();
            if(t>=a&&t<=b)return t;
        }
    }
    void amplitude(Line& l,Fit t){
        double upper=l.z?amax:1.;
        l.a=t.mean+t.sd*tn(-t.mean/t.sd,(upper-t.mean)/t.sd);
        apply(l,1);
    }
    Line fresh(int z){
        double c=z?mu(node,z):0;
        if(z&&tau==0)c=lo+(hi-lo)*U();
        else if(z)c+=tau*tn((lo-c)/tau,(hi-c)/tau);
        return {z,c,wmin+U()*(wmax-wmin),0};
    }
    int unused(){
        int k=pick(count[node]+1-lines.size());
        for(int z=1;z<=count[node];z++){
            bool taken=false;
            for(auto l:lines)if(l.z==z){taken=true;break;}
            if(!taken&&k--==0)return z;
        }
        return -1;
    }
    // При симметричных рождениях и удалениях комбинационные множители сокращаются.
    bool jump(bool birth){
        int k=lines.size()-1;
        if(birth){
            if(k>=limit(node))return false;
            Line l=fresh(unused());
            Fit t=score(l);
            if(log(U())>=t.logbf)return false;
            amplitude(l,t);lines.push_back(l);return true;
        }
        if(!k)return false;
        int i=1+pick(k);Line l=lines[i];apply(l,-1);
        Fit t=score(l);
        if(log(U()) < -t.logbf){lines.erase(lines.begin()+i);return true;}
        amplitude(lines[i],t);return false;
    }
    void update(int i){
        Line &l=lines[i],q=l;apply(l,-1);
        Fit t=score(l);
        const double scales[]={.004,.012,.035,.1,.3,.85,2.}; double scale=scales[pick(7)];
        if(i)q.c+=scale*G();
        q.w+=scale*G();
        if((!i||(q.c>=lo&&q.c<=hi))&&q.w>=wmin&&q.w<=wmax){
            Fit v=score(q);
            double p=i&&tau>0?(.5/(tau*tau))*(pow(l.c-mu(node,l.z),2)-pow(q.c-mu(node,l.z),2)):0;
            if(log(U())<v.logbf-t.logbf+p){l=q;t=v;}
        }
        amplitude(l,t);
    }
    void background(){
        // Плоский приор на два коэффициента. Выборка из нормального условного закона.
        double sx=0,sxx=0,sy=0,sxy=0;
        for(int i=0;i<n;i++){
            double t=res[i]+b0+b1*x[i];sx+=x[i];sxx+=x[i]*x[i];sy+=t;sxy+=x[i]*t;
        }
        double d=sxx-sx*sx/n;
        double slope=(sxy-sx*sy/n)/d+noise*G()/sqrt(d);
        double base=(sy-slope*sx)/n+noise*G()/sqrt(n);
        for(int i=0;i<n;i++)res[i]+=b0-base+(b1-slope)*x[i];
        b0=base;b1=slope;
    }
    // Условный дальний переход. Случайный набор узлов включает текущий узел.
    bool physics(){
        constexpr int B=48;
        int pool[B];double wt[B],best=-INFINITY;
        int k=lines.size()-1;
        for(int a=0;a<B;a++){
            int j=pool[a]=a?pick(m):node;
            int b=count[j];
            double t=-log(limit(j)+1.)-lgamma(b+1.)+lgamma(b-k+1.);
            if(k>limit(j))t=-INFINITY;
            else for(int i=1;i<=k;i++){
                double v=0,c=lines[i].c;
                auto p=f+j*J;
                int z=lower_bound(p,p+b,c-39*tau)-p;
                for(;z<b&&p[z]<c+39*tau;z++)v+=density(j,z+1,c);
                if(v==0){t=-INFINITY;break;}
                t+=log(v);
            }
            wt[a]=t;best=max(t,best);
        }
        if(!isfinite(best))return false;
        double total=0;
        for(double& t:wt){total+=exp(t-best);t=total;}
        int j=pool[upper_bound(wt,wt+B,U()*total)-wt];
        bool seen[J+1]={};int labels[J+1];
        for(int i=1;i<=k;i++){
            double sum=0,cdf[J];
            for(int z=1;z<=count[j];z++){sum+=density(j,z,lines[i].c);cdf[z-1]=sum;}
            int z=1+(upper_bound(cdf,cdf+count[j],U()*sum)-cdf);
            if(seen[z])return false;
            seen[z]=true;labels[i]=z;
        }
        for(int i=1;i<=k;i++)lines[i].z=labels[i];
        int old=node;node=j;return old!=node;
    }
    int births=0,deaths=0,changes=0;
    void start(int init){
        count.resize(m);centerNorm.resize(m*J);res.assign(y,y+n);
        for(int j=0;j<m;j++)for(int z=1;z<=J;z++){
            double c=mu(j,z);
            if(tau==0){count[j]++;continue;}
            if(c<=hi&&c>=lo){
                count[j]++;
                centerNorm[j*J+z-1]=1/(tau*sqrt(2*M_PI)*(Phi((hi-c)/tau)-Phi((lo-c)/tau)));
            }
        }
        node=pick(m);
        lines.push_back({0,0,1.6,0});
        amplitude(lines[0],score(lines[0]));
        for(int i=0;i<min(limit(node),init);i++){
            auto l=fresh(unused());amplitude(l,score(l));lines.push_back(l);
        }
    }
    void step(){

            double u=U();
            if(u<.125)births+=jump(true);
            else if(u<.25)deaths+=jump(false);
            else if(u<.30){if(tau>0) changes+=physics();}
            else if(u<.37)background();
            else update(pick(lines.size()));
    }
    double rss(){return inner_product(res.begin(),res.end(),res.begin(),0.);}
    void record(double* out){
        *out++=node;*out++=lines.size()-1;*out++=b0;*out++=b1;
        *out++=inner_product(res.begin(),res.end(),res.begin(),0.);
        *out++=births;*out++=deaths;*out++=changes;
        for(auto l:lines){*out++=l.z;*out++=l.c;*out++=l.w;*out++=l.a;}
    }
    bool exchange(Sampler& other){
        double ratio=.5*(rss()-other.rss())*(1/(noise*noise)-1/(other.noise*other.noise));
        if(log(U())>ratio)return false;
        swap(res,other.res);swap(lines,other.lines);swap(node,other.node);
        swap(b0,other.b0);swap(b1,other.b1);
        return true;
    }
};
extern "C" void chain(int n,int m,int cap,const double*x,const double*y,const double*f,double noise,double tau,double amax,int seed,int init,int burn,int steps,int thin,int replicas,double* out,double* swaps){
    vector<Sampler> group;
    for(int r=0;r<replicas;++r){
        group.push_back(Sampler{n,m,cap,x,y,f,noise*pow(1.20,r),tau,amax,mt19937_64(seed+64483*r)});
        group.back().start(init);
    }
    for(int t=-burn;t<steps;t++){
        if(t==0)group[0].births=group[0].deaths=group[0].changes=0;
        for(auto& s:group)s.step();
        if((t+1)%25==0){
            for(int r=abs((t+1)/25)%2;r<replicas-1;r+=2){
                bool ok=group[r].exchange(group[r+1]);
                if(t>=0){swaps[2*r]+=ok;swaps[2*r+1]++;}
            }
        }
        if(t>=0&&(t+1)%thin==0){
            group[0].record(out);
            out+=8+4*(cap+1);
        }
    }
}
