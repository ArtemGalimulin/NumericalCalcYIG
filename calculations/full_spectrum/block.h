// Переход сразу к новому образцу и новым назначениям. Центры пока остаются на месте.
// При данном узле последовательно выбираем свободные номера в порядке частот центров.
// Текущие номера оцениваются по той же вероятности предложения.
void block_move(vector<Sampler> &v){
    auto &g=v.front();
    vector<vector<int>> order(v.size()),proposal(v.size()),chosen;
    for(int i=0;i<v.size();i++){
        auto &l=v[i].lines;
        order[i].resize(l.size()-1);
        iota(order[i].begin(),order[i].end(),1);
        sort(order[i].begin(),order[i].end(),[&](int a,int b){return l[a].c<l[b].c;});
        proposal[i].resize(l.size());
    }
    int winner=0;
    double best=-INFINITY;
    for(int r=0;r<24;r++){
        int j=r?g.pick(g.m):g.node;
        double logw=0;
        for(int i=0;i<v.size();i++){
            auto &s=v[i];
            int b=s.count[j],k=order[i].size();
            if(k>s.limit(j)){logw=-INFINITY;break;}
            logw-=log(s.limit(j)+1.)+lgamma(b+1.)-lgamma(b-k+1.);
            bool used[J+1]={};
            for(int t:order[i]){
                double scores[J+1],best_score=-INFINITY;
                for(int z=1;z<=b;z++)if(!used[z]){
                    double u=(s.lines[t].c-s.mu(j,z))/s.tau;
                    scores[z]=-.5*u*u+log(s.centerNorm[j*J+z-1]);
                    best_score=max(best_score,scores[z]);
                }
                double total=0;
                for(int z=1;z<=b;z++)if(!used[z]){
                    scores[z]=exp(scores[z]-best_score);total+=scores[z];
                }
                logw+=best_score+log(total);
                int z=s.lines[t].z;
                if(r){
                    double x=s.U()*total;
                    for(z=1;z<=b;z++)if(!used[z]&&(x-=scores[z])<0)break;
                    if(z>b)for(z=b;used[z];z--){}
                }
                used[z]=true;proposal[i][t]=z;
            }
        }
        logw-=log(-log(g.U()));
        if(logw>best){best=logw;winner=j;chosen=proposal;}
    }
    for(int i=0;i<v.size();i++){
        auto &s=v[i];
        s.changes+=winner!=s.node;s.node=winner;
        for(int t:order[i])s.lines[t].z=chosen[i][t];
    }
}
