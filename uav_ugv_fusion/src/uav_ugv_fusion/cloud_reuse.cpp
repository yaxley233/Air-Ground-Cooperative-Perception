// Optional extension to the surface receiver. Compile both in the SAME shared
// object so the only pointers read here come from this build of surface_new.
#include "surface_batch.cpp"
#include <memory>
#include <numeric>

namespace {
using Vec = std::array<double,3>;
using Scores = std::array<double,24>;
struct AirPoint {
    int label;
    bool ego;
    double cost;
};
struct Vote {
    uint64_t epoch=0, region=0;
    Scores prob;
    size_t hits[4];
    int count, duplicates;
};

int top(const double* p) {
    return static_cast<int>(std::max_element(p,p+24)-p);
}
int bin(double p) { return (p>=.50)+(p>=.75)+(p>=.90); }
bool inside(const Vec& v,const double* b) {
    return v[0]>=b[0] && v[0]<b[2] && v[1]>=b[1] && v[1]<b[3];
}
bool self_hit(const Vec& v,const double* ego) {
    if (!ego) return false;
    double x=v[0]-ego[0], y=v[1]-ego[1], z=v[2]-ego[2];
    return std::abs(ego[3]*x+ego[4]*y)<=ego[5] && std::abs(ego[3]*y-ego[4]*x)<=ego[6]
        && z>=-ego[7] && z<=ego[8];
}
double dot(const double* p,const double* c) {
    return std::inner_product(p,p+24,c,0.);
}

struct Reuse {
    bool entropy_weighting=false;
    // Uncertainty of a single view after temporal decay. Use the same floor
    // as the original surface_batch entropy mode, now on matched surfaces.
    static double confidence(const Scores& p) {
        double h=0.;
        for(double value:p) if(value>0.) h-=value*std::log(value);
        return std::max(.05,1.-h/std::log(24.));
    }
    uint64_t epoch=0;
    std::vector<AirPoint> remote;
    std::vector<Vote> votes;
    std::vector<size_t> ground_ids,air_ids;
    std::vector<uint8_t> removed;

    void reset(const Map& air,const double* costs,const double* ego) {
        ++epoch;
        remote.resize(air.cells.size());
        // Each aircraft surface belongs to the same exposure. Its top class
        // is invariant under decay toward the uniform distribution.
        for (size_t i=0;i<air.cells.size();++i) {
            const auto& c=air.cells[i];
            const int label=top(c.prob[1]);
            remote[i]={label,label==20 && self_hit(c.xyz,ego),dot(c.prob[1],costs)};
        }
    }

    // Query the native 20 cm voxel index. All possible neighbours within
    // one voxel width are in the 27 cells around the UGV surface.
    void search(const Map& air,const Cell& c,const double* b,const double* param,Vote& vote) const {
        const double radius=param[0];
        double dd[4];
        size_t idx[4];
        int n=0;
        for(int dx=-1;dx<=1;++dx) for(int dy=-1;dy<=1;++dy) for(int dz=-1;dz<=1;++dz) {
            auto it=air.voxels.find(c.key + int64_t(dx)*(1LL<<42) + int64_t(dy)*(1LL<<21) + dz);
            if (it==air.voxels.end()) continue;
            for(size_t k:it->second) {
                const auto& v=air.navigation[k].xyz;
                if (remote[k].ego || !inside(v,b)) continue;
                double x=c.xyz[0]-v[0],y=c.xyz[1]-v[1],z=c.xyz[2]-v[2];
                double d=x*x+y*y+z*z;
                if (d>=radius*radius || (n==4 && d>=dd[3])) continue;
                int p=std::min(n,3);
                while(p && d<dd[p-1]) { dd[p]=dd[p-1];idx[p]=idx[p-1];--p; }
                dd[p]=d;idx[p]=k;
                if(n<4) ++n;
            }
        }
        vote.count=vote.duplicates=0;
        double sum=0., weights[4];
        // Match the reference: keep the nearest four BEFORE the height test.
        for (int i=0;i<n;++i) {
            size_t k=idx[i];
            double d=std::sqrt(dd[i]);
            if (d>=radius || std::abs(c.xyz[2]-air.navigation[k].xyz[2])>param[1]) continue;
            if (d<=param[2]) vote.hits[vote.duplicates++]=k;
            double w=1.-d/radius;
            weights[vote.count]=w*w;
            sum+=w*w;
            idx[vote.count++]=k;
        }
        if(!vote.count) return;
        vote.prob.fill(0.);
        for(int i=0;i<vote.count;++i) {
            double w=weights[i]/sum;
            const auto& p=air.cells[idx[i]].prob[1];
            for(int j=0;j<24;++j) vote.prob[j]+=p[j]*w;
        }
    }

    int64_t project(Map& car,Map& air,double now,double stamp,const double* b,const double* costs,
                    const double* param,const uint8_t* rigid,const double* table,
                    int64_t capacity,double* points,double* price,int64_t* labels,
                    uint8_t* sources,int64_t* stats) {
        ground_ids.clear();air_ids.clear();
        car.visit_index(b,[&](size_t k){ground_ids.push_back(k);});
        air.visit_index(b,[&](size_t k){air_ids.push_back(k);});
        if (int64_t(ground_ids.size()+air_ids.size())>capacity || remote.size()!=air.cells.size()) return -1;
        if (air_ids.empty()) return -2;
        if (votes.size()<car.cells.size()) votes.resize(car.cells.size());
        removed.assign(remote.size(),0);
        const double decay=std::pow(2.,-(now-stamp)/10.), uniform=(1.-decay)/24.;
        const double base=uniform*std::accumulate(costs,costs+24,0.);
        const int64_t n=ground_ids.size();
        int64_t matches=0,changed=0,hits=0,edge=0;
        int64_t air_favored=0,weight_millionths=0;
        #pragma omp parallel for schedule(static) num_threads(4) if(n>5000) reduction(+:matches,changed,hits,edge,air_favored,weight_millionths)
        for(int64_t i=0;i<n;++i) {
            const size_t id=ground_ids[i];
            const Cell& c=car.cells[id];
            auto& vote=votes[id];
            const auto& x=c.xyz;
            // A cropped neighbourhood is recomputed, never reused as an interior vote.
            const double r=param[0];
            const bool interior=x[0]-r>=b[0] && x[1]-r>=b[1] && x[0]+r<b[2] && x[1]+r<b[3];
            if(interior && vote.epoch==epoch && vote.region==c.region) {
                ++hits;
            } else {
                if(!interior) ++edge;
                search(air,c,b,param,vote);
                vote.epoch=interior ? epoch : 0;
                vote.region=c.region;
            }
            // The UGV may have a different class distribution at the very
            // same XYZ. Read its latest evidence; never feed a posterior back.
            const double age=std::pow(2.,-(now-c.time[0])/10.);
            Scores car_p;
            for(int j=0;j<24;++j) car_p[j]=c.prob[0][j]*age+(1.-age)/24.;
            int local=top(car_p.data()), label=local;
            if(vote.count) {
                ++matches;
                const int a=top(vote.prob.data());
                double w=.5;
                if(entropy_weighting) {
                    Scores air_p;
                    for(int j=0;j<24;++j) air_p[j]=vote.prob[j]*decay+uniform;
                    const double a_score=confidence(air_p);
                    w=a_score/(a_score+confidence(car_p));
                    air_favored+=w>.5;
                    weight_millionths+=std::llround(w*1.e6);
                } else if(table) {
                    const int ci=bin(car_p[local]), ai=bin(vote.prob[a]*decay+uniform);
                    w=vote.count>=param[3] ? table[((local*24+a)*4+ci)*4+ai] : 0.;
                }
                if(w>0.) {
                    Scores fused;
                    for(int j=0;j<24;++j) fused[j]=(1.-w)*car_p[j]+w*(vote.prob[j]*decay+uniform);
                    const int proposal=top(fused.data());
                    if(!table || proposal==a) { label=proposal; car_p=fused; }
                }
            }
            std::copy(x.begin(),x.end(),points+3*i);
            labels[i]=label;
            price[i]=dot(car_p.data(),costs);
            sources[2*i]=1;sources[2*i+1]=label!=local;
            changed+=label!=local;
        }
        // Several car surfaces may own the same aircraft hit. Reduce this
        // once in order, with the ORIGINAL local class deciding protection.
        for(size_t id:ground_ids) {
            const auto& v=votes[id];
            if(!v.duplicates) continue;
            const bool solid=rigid[top(car.cells[id].prob[0])];
            for(int h=0;h<v.duplicates;++h) {
                size_t a=v.hits[h];
                if(solid || !rigid[remote[a].label]) removed[a]=1;
            }
        }
        int64_t count=n,self=0;
        for(size_t id:air_ids) {
            if(remote[id].ego) { ++self; continue; }
            if(removed[id]) continue;
            const auto& x=air.navigation[id].xyz;
            std::copy(x.begin(),x.end(),points+3*count);
            labels[count]=remote[id].label;
            price[count]=remote[id].cost*decay+base;
            sources[2*count]=0;sources[2*count+1]=1;
            ++count;
        }
        stats[0]=n;stats[1]=count-n;stats[2]=matches;stats[3]=changed;
        stats[4]=hits;stats[5]=edge;stats[6]=self;stats[7]=air_ids.size();
        if(entropy_weighting) {
            stats[8]=air_favored;
            stats[9]=weight_millionths;
        }
        return count;
    }
};
} // namespace

extern "C" {
void* reuse_new() { return new(std::nothrow) Reuse; }
// Separate entry point keeps the original ABI (8 counters) intact, and
// prevents accidentally using an equal-only library for entropy fusion.
void* reuse_new_entropy() {
    auto* p=new(std::nothrow) Reuse;
    if(p) p->entropy_weighting=true;
    return p;
}
void reuse_delete(void* p) { delete static_cast<Reuse*>(p); }
int64_t reuse_snapshot(void* p,void* g,void* a,int reset,double now,double stamp,
                       const double* bounds,const double* costs,const double* param,
                       const uint8_t* rigid,const double* table,const double* ego,int64_t capacity,
                       double* xyz,double* prices,int64_t* labels,uint8_t* sources,int64_t* stats) {
    if (!p || !g || !a || !(param[0]>0. && param[0]<=.2)) return -3;
    auto& car=*static_cast<Map*>(g);auto& air=*static_cast<Map*>(a);
    if(!car.expire(now) || !air.expire(now) || !std::isfinite(stamp) || now<stamp || now-stamp>30.) return -4;
    auto& cache=*static_cast<Reuse*>(p);
    try {
        if(reset) cache.reset(air,costs,ego);
        return cache.project(car,air,now,stamp,bounds,costs,param,rigid,table,capacity,
                             xyz,prices,labels,sources,stats);
    } catch (...) { return -5; }
}
}
