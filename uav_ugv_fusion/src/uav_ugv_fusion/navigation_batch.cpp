// Deterministic eight-neighbour A*: same costs, diagonal guards and heap ties as
// the Python planner. No fixed expansion budget or resolution reduction.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <tuple>
#include <vector>
extern "C" int64_t ground_path(const float* cost,const uint8_t* target,int n,
                              int sx,int sy,int gx,int gy,int64_t* path,int64_t* expanded) {
    *expanded=0;
    if(n<=0 || sx<0 || sy<0 || sx>=n || sy>=n) return 0;
    const int start=sx*n+sy;
    const double inf=std::numeric_limits<double>::infinity();
    std::vector<double> distance(n*n,inf);
    std::vector<int> parent(n*n,-1);
    using Entry=std::tuple<double,int,int,double>;
    std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> queue;
    queue.emplace(0.,sx,sy,0.);distance[start]=0.;
    const int dx[8]={1,-1,0,0,1,1,-1,-1},dy[8]={0,0,1,-1,1,-1,1,-1};
    while(!queue.empty()) {
        auto [priority,x,y,arrival]=queue.top();queue.pop();
        int a=x*n+y;
        if(arrival>distance[a]) continue;
        ++*expanded;
        if(target[a]) {
            std::vector<int> reverse;
            for(int k=a;k!=-1;k=parent[k])reverse.push_back(k);
            std::reverse(reverse.begin(),reverse.end());
            for(size_t i=0;i<reverse.size();++i){path[2*i]=reverse[i]/n;path[2*i+1]=reverse[i]%n;}
            return reverse.size();
        }
        for(int k=0;k<8;++k){
            int xx=x+dx[k],yy=y+dy[k],b=xx*n+yy;
            if(xx<0 || yy<0 || xx>=n || yy>=n || !std::isfinite(cost[b]))continue;
            if(dx[k] && dy[k] && (!std::isfinite(cost[xx*n+y]) || !std::isfinite(cost[x*n+yy])))continue;
            double v=distance[a]+std::hypot(dx[k],dy[k])*cost[b];
            if(v<distance[b]){distance[b]=v;parent[b]=a;queue.emplace(v+std::hypot(xx-gx,yy-gy),xx,yy,v);}
        }
    }
    return 0;
}
