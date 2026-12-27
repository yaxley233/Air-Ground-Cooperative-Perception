// Batch execution of the normal-free average SurfaceMap contract.
// Surface coordinates remain the first observed point; same-frame points never
// accumulate confidence. The Python E2E compares this backend to SurfaceMap.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

struct Cell {
    std::array<double,3> xyz{};
    std::array<double,2> time{{-INFINITY,-INFINITY}};
    std::array<int64_t,2> obs{{-1,-1}};
    double prob[2][24]{};
    double evidence_count[2]{};
    uint8_t context[2]{};
    uint64_t key=0, region=0;
    bool live=false;
};
static uint64_t key(double x,double y,double z) {
    return ((uint64_t)((int64_t)std::floor(x/.2)+1048576)*2097152+
            (uint64_t)((int64_t)std::floor(y/.2)+1048576))*2097152+
            (uint64_t)((int64_t)std::floor(z/.2)+1048576);
}
struct NavigationCell {
    std::array<double,3> xyz{};
    double reference=0.,cost_delta=0.;
    uint64_t region=0;
    int64_t label=0;
    bool live=false,dirty=true;
    uint8_t active[2]{};
};
// Optional live-only provenance. Keep Cell/archive ABI unchanged. Each source
// owns its measured XYZ; a remote first point can never become a local anchor.
struct LayeredCell {
    double xyz[2][3]{};
    // normal XYZ, incidence cosine, normal quality, measured registration
    // residual (NaN = unavailable), empirical reliability.
    double metrics[2][7]{};
};
struct Map {
    struct OrderedRef { uint64_t key,region;size_t index; };
    struct OrderedBucket {
        std::vector<OrderedRef> order,pending;
        size_t count=0;
        bool dirty=false;
    };
    struct Expiration { int source;int64_t obs;std::vector<size_t> ids; };
    std::vector<Cell> cells;
    std::vector<NavigationCell> navigation;
    std::array<double,24> navigation_weights{};
    bool navigation_weights_ready=false;
    double uniform_cost=0.;
    uint64_t navigation_rebuilds=0,navigation_hits=0;
    std::vector<size_t> free;
    std::unordered_map<uint64_t,std::vector<size_t>> voxels;
    std::unordered_set<uint64_t> seen;
    uint64_t next=0;
    size_t peak=0, count=0, capacity=1000000;
    double last=-INFINITY;
    bool archive=false;
    bool layered=false;
    double layer_tolerance=.05;
    double unknown_quality=.15,registration_scale=.1,unknown_registration=.25;
    const double* input_metrics=nullptr;
    std::vector<LayeredCell> provenance;
    // Optional research fusion. Mode zero retains the established arithmetic.
    int fusion_mode=0;
    const uint8_t* input_context=nullptr;
    const double* input_strength=nullptr;
    std::vector<double> calibration;
    std::array<uint8_t,24> rigid{};
    std::vector<OrderedRef> order;
    // X-major key order allows independently sorted 6.4m strips to be joined
    // in exactly the original key/region order. Local exports visit only the
    // intersecting strips; no full-map merge is needed for navigation.
    std::map<uint64_t,OrderedBucket> strips;
    std::multimap<double,Expiration> expiration;
    size_t expiry_references=0;
    bool has_window=false;
    std::array<double,4> window{},pruned_window{};
    uint64_t window_excluded=0,window_retired=0;
    bool order_dirty=false;
    static uint64_t strip_key(uint64_t k) { return k>>47; }
    static uint64_t strip_x(double x) { return static_cast<uint64_t>(static_cast<int64_t>(std::floor(x/.2))+1048576)>>5; }
    void index_cell(size_t i) {
        const auto& c=cells[i];
        if(navigation.size()<=i) navigation.resize(i+1);
        auto& summary=navigation[i];summary=NavigationCell();
        if(layered) {
            if(provenance.size()<=i) provenance.resize(i+1);
            provenance[i]=LayeredCell();
        }
        summary.xyz=c.xyz;summary.region=c.region;summary.live=true;
        auto& bucket=strips[strip_key(c.key)];
        bucket.pending.push_back({c.key,c.region,i});++bucket.count;
        bucket.dirty=true;order_dirty=true;
    }
    const std::vector<OrderedRef>& ordered_bucket(OrderedBucket& bucket) {
        if(!bucket.dirty) return bucket.order;
        auto invalid=[&](const OrderedRef& r) {
            return !navigation[r.index].live || navigation[r.index].region!=r.region;
        };
        auto& existing=bucket.order;auto& pending=bucket.pending;
        existing.erase(std::remove_if(existing.begin(),existing.end(),invalid),existing.end());
        pending.erase(std::remove_if(pending.begin(),pending.end(),invalid),pending.end());
        auto less=[](const OrderedRef& a,const OrderedRef& b) {
            return a.key==b.key?a.region<b.region:a.key<b.key;
        };
        std::sort(pending.begin(),pending.end(),less);
        size_t split=existing.size();
        existing.insert(existing.end(),pending.begin(),pending.end());
        std::inplace_merge(existing.begin(),existing.begin()+split,existing.end(),less);
        pending.clear();bucket.dirty=false;
        return existing;
    }
    const std::vector<OrderedRef>& ordered() {
        if(!order_dirty) return order;
        order.clear();order.reserve(count);
        for(auto& strip:strips) {
            const auto& entries=ordered_bucket(strip.second);
            order.insert(order.end(),entries.begin(),entries.end());
        }
        order_dirty=false;
        return order;
    }
    template<class Visitor> void visit_index(const double* bounds,Visitor visitor) {
        if(!bounds) {
            for(const auto& entry:ordered()) visitor(entry.index);
            return;
        }
        const auto first=strip_x(bounds[0]),last_strip=strip_x(std::nextafter(bounds[2],-INFINITY));
        for(auto it=strips.lower_bound(first);it!=strips.end() && it->first<=last_strip;++it)
            for(const auto& entry:ordered_bucket(it->second)) {
                const auto& c=navigation[entry.index];
                if(c.xyz[0]>=bounds[0] && c.xyz[1]>=bounds[1] && c.xyz[0]<bounds[2] && c.xyz[1]<bounds[3]) visitor(entry.index);
            }
    }
    template<class Visitor> void visit(const double* bounds,Visitor visitor) {
        visit_index(bounds,[&](size_t i){visitor(cells[i]);});
    }
    size_t window_capacity(const double* bounds) const {
        const auto first=strip_x(bounds[0]),last_strip=strip_x(std::nextafter(bounds[2],-INFINITY));
        size_t result=0;
        for(auto it=strips.lower_bound(first);it!=strips.end() && it->first<=last_strip;++it) result+=it->second.count;
        return result;
    }
    void retire(size_t i) {
        auto& c=cells[i];if(!c.live) return;
        auto it=voxels.find(c.key);
        if(it!=voxels.end()) {
            auto& ids=it->second;ids.erase(std::remove(ids.begin(),ids.end(),i),ids.end());
            if(ids.empty()) voxels.erase(it);
        }
        auto strip=strips.find(strip_key(c.key));
        if(strip!=strips.end()) {
            --strip->second.count;strip->second.dirty=true;
            if(!strip->second.count) strips.erase(strip);
        }
        c.live=false;navigation[i].live=false;free.push_back(i);--count;order_dirty=true;
    }
    bool expire(double now) {
        if (!std::isfinite(now) || now<last) return false;
        if (now==last) return true;
        last=now;
        if(archive) return true;
        while(!expiration.empty() && now-expiration.begin()->first>30.) {
            auto event=std::move(expiration.begin()->second);expiration.erase(expiration.begin());
            expiry_references-=event.ids.size();
            for(size_t i:event.ids) {
                auto& c=cells[i];
                // A refreshed source or recycled slot must not be erased by
                // the expiration of an earlier observation of that index.
                if(!c.live || c.obs[event.source]!=event.obs) continue;
                c.obs[event.source]=-1;c.time[event.source]=-INFINITY;navigation[i].dirty=true;
                if(c.obs[0]<0 && c.obs[1]<0) retire(i);
            }
        }
        return true;
    }
};
// Pool at the newest source time, then apply the common ten-second decay.
// This preserves exact agreement between queries and the navigation cache.
static void research_probability(const Map& m,const Cell& c,double now,double* out) {
    if(m.layered) {
        const auto& provenance=m.provenance[&c-m.cells.data()];
        double weight[2]{},total=0.;
        for(int s=0;s<2;++s)if(c.obs[s]>=0) {
            const double residual=provenance.metrics[s][5];
            double reg=std::isfinite(residual)?1./std::pow(1.+residual/m.registration_scale,2.):m.unknown_registration;
            weight[s]=std::max(m.unknown_quality,provenance.metrics[s][6])*reg;
            total+=weight[s];
        }
        for(int j=0;j<24;++j) {
            double value=0.;
            for(int s=0;s<2;++s)if(c.obs[s]>=0) {
                double age=std::pow(2.,-(now-c.time[s])/10.);
                value+=weight[s]*(c.prob[s][j]*age+(1.-age)/24.);
            }
            out[j]=value/total;
        }
        return;
    }
    double q[2][24]{},w[2]{},task_loss[2]{};
    int label[2]{};const double ref=std::max(c.time[0],c.time[1]);
    const int mode=m.fusion_mode;
    for(int s=0;s<2;++s) {
        if(c.obs[s]<0)continue;
        const double* p=c.prob[s];int pred=0;
        for(int j=1;j<24;++j)if(p[j]>p[pred])pred=j;
        int bin=std::min(7,static_cast<int>(p[pred]*8));
        int context=std::min(5,static_cast<int>(c.context[s]));
        const double* cal=m.calibration.empty()?p:&m.calibration[(((s*6+context)*24+pred)*8+bin)*24];
        for(int j=0;j<24;++j)q[s][j]=(mode==5 || mode==6 || mode==8)?.5*(p[j]+cal[j]):p[j];
        for(int j=1;j<24;++j)if(q[s][j]>q[s][label[s]])label[s]=j;
        w[s]=1.;
        if(mode==2 || mode==7)w[s]=c.evidence_count[s];
        if(mode==3) {
            double entropy=0.;for(int j=0;j<24;++j)if(p[j]>0)entropy-=p[j]*std::log(p[j]);
            w[s]=std::max(.05,1.-entropy/std::log(24.));
        }
        if(mode==4 || mode==6 || mode==8)w[s]=std::max(.05,cal[pred]);
        double hard=0.;for(int j=0;j<24;++j)if(m.rigid[j])hard+=cal[j];
        task_loss[s]=m.rigid[label[s]]?(1.-hard):4.*hard;
    }
    if((mode==6 || mode==8) && c.obs[0]>=0 && c.obs[1]>=0 && m.rigid[label[0]]!=m.rigid[label[1]])
        for(int s=0;s<2;++s)w[s]=std::min(10.,1./(.1+task_loss[s]));
    const double total=w[0]+w[1];
    const double decay=std::pow(2.,-(m.archive?0.:now-ref)/10.);
    for(int j=0;j<24;++j) {
        double value=0.;
        for(int s=0;s<2;++s)if(c.obs[s]>=0) {
            double age=std::pow(2.,-(ref-c.time[s])/10.);
            value+=w[s]*(q[s][j]*age+(1.-age)/24.);
        }
        if(mode==2 || mode==7)value=(value+.001)/(total+.024);
        else value/=total;
        out[j]=value*decay+(1.-decay)/24.;
    }
    if(mode==8) {
        double original[24]{};const int active=(c.obs[0]>=0)+(c.obs[1]>=0);
        for(int s=0;s<2;++s)if(c.obs[s]>=0) {
            const double age=std::pow(2.,-((m.archive?ref:now)-c.time[s])/10.);
            for(int j=0;j<24;++j)original[j]+=(c.prob[s][j]*age+(1.-age)/24.)/active;
        }
        int a=0,b=0;for(int j=1;j<24;++j){if(original[j]>original[a])a=j;if(out[j]>out[b])b=j;}
        if(m.rigid[a] && !m.rigid[b])std::copy(original,original+24,out);
    }
}
extern "C" {
int surface_layered_enable(void* ptr,double layer_tolerance) {
    auto& m=*static_cast<Map*>(ptr);
    if(m.count || m.archive || !std::isfinite(layer_tolerance) || layer_tolerance<=0 || layer_tolerance>.1) return -1;
    m.layered=true;m.layer_tolerance=layer_tolerance;return 0;
}
void surface_layered_input(void* ptr,const double* metrics) {
    static_cast<Map*>(ptr)->input_metrics=metrics;
}
int surface_layered_weights(void* ptr,double unknown_quality,double registration_scale,double unknown_registration) {
    if(!std::isfinite(unknown_quality) || !std::isfinite(registration_scale) || !std::isfinite(unknown_registration) ||
       unknown_quality<=0 || unknown_quality>1 || registration_scale<=0 || unknown_registration<=0 || unknown_registration>1)return -1;
    auto& m=*static_cast<Map*>(ptr);m.unknown_quality=unknown_quality;
    m.registration_scale=registration_scale;m.unknown_registration=unknown_registration;
    return 0;
}
// Row order: XYZ, source stamp, normal XYZ, incidence, normal quality,
// registration residual, empirical reliability. Identity: slot/region/source/obs.
int64_t surface_layered_snapshot(void* ptr,double now,const double* bounds,
                                double* detail,float* probability,int64_t* identity) {
    auto& m=*static_cast<Map*>(ptr);
    if(!m.layered || !m.expire(now)) return -1;
    int64_t row=0;
    // Association displacement is <= .1m. Include border cells before testing
    // their own source coordinates; remote-first XYZ cannot clip a local row.
    double expanded[4];
    if(bounds) {for(int j=0;j<4;++j)expanded[j]=bounds[j]+(j<2?-.11:.11);}
    m.visit_index(bounds?expanded:nullptr,[&](size_t i) {
        const auto& c=m.cells[i];const auto& p=m.provenance[i];
        for(int s=0;s<2;++s) {
            if(c.obs[s]<0)continue;
            const double* x=p.xyz[s];
            if(bounds && !(x[0]>=bounds[0] && x[1]>=bounds[1] && x[0]<bounds[2] && x[1]<bounds[3]))continue;
            std::copy(x,x+3,detail+11*row);detail[11*row+3]=c.time[s];
            std::copy(p.metrics[s],p.metrics[s]+7,detail+11*row+4);
            for(int j=0;j<24;++j)probability[24*row+j]=c.prob[s][j];
            identity[4*row]=i;identity[4*row+1]=c.region;
            identity[4*row+2]=s;identity[4*row+3]=c.obs[s];++row;
        }
    });
    return row;
}
// Navigation-only source export. Full semantic storage/query and snapshot above
// retain their original definitions. Group sums cast each class to float first,
// then accumulate in ascending class order, matching the Python full exporter.
static int64_t layered_navigation_groups(void* ptr,double now,const double* bounds,
                                        const double* class_cost,const uint8_t* group_mask,int group_count,
                                        double* detail,float* groups,double* raw_cost,
                                        int32_t* labels,int64_t* identity) {
    auto& m=*static_cast<Map*>(ptr);
    if(!m.layered || !m.expire(now))return -1;
    std::vector<std::vector<int>> classes(group_count);
    for(int g=0;g<group_count;++g)for(int j=0;j<24;++j)if(group_mask[24*g+j])classes[g].push_back(j);
    double expanded[4];
    if(bounds)for(int j=0;j<4;++j)expanded[j]=bounds[j]+(j<2?-.11:.11);
    int64_t row=0;
    m.visit_index(bounds?expanded:nullptr,[&](size_t i) {
        const auto& c=m.cells[i];const auto& p=m.provenance[i];
        for(int s=0;s<2;++s) {
            if(c.obs[s]<0)continue;
            const auto* x=p.xyz[s];
            if(bounds && !(x[0]>=bounds[0] && x[1]>=bounds[1] && x[0]<bounds[2] && x[1]<bounds[3]))continue;
            std::copy(x,x+3,detail+11*row);detail[11*row+3]=c.time[s];
            std::copy(p.metrics[s],p.metrics[s]+7,detail+11*row+4);
            float probability[24];int32_t label=0;double cost=0.;
            for(int j=0;j<24;++j) {
                probability[j]=static_cast<float>(c.prob[s][j]);
                if(probability[j]>probability[label])label=j;
                cost+=static_cast<double>(probability[j])*class_cost[j];
            }
            for(int g=0;g<group_count;++g) {
                float sum=0.;for(int j:classes[g])sum+=probability[j];groups[group_count*row+g]=sum;
            }
            labels[row]=label;raw_cost[row]=cost;
            identity[4*row]=i;identity[4*row+1]=c.region;
            identity[4*row+2]=s;identity[4*row+3]=c.obs[s];++row;
        }
    });
    return row;
}
// Keep the v2 five-group ABI, including its output stride. A different symbol
// opts into six groups so an old caller can never allocate the wrong buffer.
int64_t surface_layered_navigation(void* ptr,double now,const double* bounds,
                                  const double* class_cost,const uint8_t* group_mask,
                                  double* detail,float* groups,double* raw_cost,
                                  int32_t* labels,int64_t* identity) {
    return layered_navigation_groups(ptr,now,bounds,class_cost,group_mask,5,detail,groups,raw_cost,labels,identity);
}
int64_t surface_layered_navigation_v3(void* ptr,double now,const double* bounds,
                                     const double* class_cost,const uint8_t* group_mask,
                                     double* detail,float* groups,double* raw_cost,
                                     int32_t* labels,int64_t* identity) {
    return layered_navigation_groups(ptr,now,bounds,class_cost,group_mask,6,detail,groups,raw_cost,labels,identity);
}
int64_t surface_layered_retract_remote(void* ptr,double now,const int64_t* identity,
                                       const double* expected_stamp,int64_t n) {
    auto& m=*static_cast<Map*>(ptr);
    if(!m.layered || !m.expire(now))return -1;
    int64_t removed=0;
    for(int64_t j=0;j<n;++j) {
        const auto* id=identity+4*j;
        if(id[0]<0 || static_cast<size_t>(id[0])>=m.cells.size() || id[2]!=1)continue;
        auto& c=m.cells[id[0]];
        if(!c.live || c.region!=static_cast<uint64_t>(id[1]) || c.obs[1]<0 ||
           c.obs[1]!=id[3] || c.time[1]!=expected_stamp[j])continue;
        c.obs[1]=-1;c.time[1]=-INFINITY;c.evidence_count[1]=0;
        m.navigation[id[0]].dirty=true;++removed;
        if(c.obs[0]<0)m.retire(id[0]);
    }
    return removed;
}
// Compact local-window retraction export: no local rows or 24-class arrays.
int64_t surface_layered_remote_candidates(void* ptr,double now,const double* bounds,
                                          double* detail,int64_t* identity) {
    auto& m=*static_cast<Map*>(ptr);
    if(!m.layered || !m.expire(now))return -1;
    double expanded[4];for(int j=0;j<4;++j)expanded[j]=bounds[j]+(j<2?-.11:.11);
    int64_t row=0;
    m.visit_index(expanded,[&](size_t i) {
        const auto& c=m.cells[i];if(c.obs[1]<0)return;
        const auto& p=m.provenance[i];const auto* x=p.xyz[1];
        if(!(x[0]>=bounds[0] && x[1]>=bounds[1] && x[0]<bounds[2] && x[1]<bounds[3]))return;
        std::copy(x,x+3,detail+5*row);detail[5*row+3]=c.time[1];detail[5*row+4]=p.metrics[1][5];
        identity[4*row]=i;identity[4*row+1]=c.region;identity[4*row+2]=1;identity[4*row+3]=c.obs[1];++row;
    });
    return row;
}
void* surface_new() { return new Map(); }
int surface_set_fusion(void* ptr,int mode,const double* calibration,const uint8_t* rigid) {
    Map& m=*static_cast<Map*>(ptr);
    if(mode<0 || mode>8 || m.count || m.archive)return -1;
    m.fusion_mode=mode;
    if(calibration)m.calibration.assign(calibration,calibration+2*6*24*8*24);
    if(rigid)std::copy(rigid,rigid+24,m.rigid.begin());
    return 0;
}
void surface_input_context(void* ptr,const uint8_t* context) {static_cast<Map*>(ptr)->input_context=context;}
void surface_input_strength(void* ptr,const double* strength) {static_cast<Map*>(ptr)->input_strength=strength;}
void surface_set_capacity(void* ptr,int64_t capacity) {
    if(capacity>0) static_cast<Map*>(ptr)->capacity=static_cast<size_t>(capacity);
}
void surface_set_archive(void* ptr,int enabled) { static_cast<Map*>(ptr)->archive=enabled!=0; }
int64_t surface_set_window(void* ptr,double now,const double* bounds,double step) {
    Map& m=*static_cast<Map*>(ptr);if(m.archive || !m.expire(now)) return -1;
    bool prune=!m.has_window;
    for(int j=0;j<4;++j) prune=prune || std::abs(bounds[j]-m.pruned_window[j])>=step;
    std::copy(bounds,bounds+4,m.window.begin());m.has_window=true;
    int64_t removed=0;
    if(prune) {
        for(size_t i=0;i<m.cells.size();++i) {
            const auto& c=m.cells[i];
            if(c.live && !(c.xyz[0]>=bounds[0] && c.xyz[1]>=bounds[1] && c.xyz[0]<bounds[2] && c.xyz[1]<bounds[3])) {
                m.retire(i);++removed;
            }
        }
        std::copy(bounds,bounds+4,m.pruned_window.begin());m.window_retired+=removed;
    }
    return removed;
}
int64_t surface_window_capacity(void* ptr,double now,const double* bounds) {
    Map& m=*static_cast<Map*>(ptr);if(!m.expire(now)) return -1;
    return m.window_capacity(bounds);
}
void surface_working_stats(void* ptr,int64_t* stats) {
    const Map& m=*static_cast<Map*>(ptr);
    stats[0]=m.count;stats[1]=m.cells.size();stats[2]=m.cells.capacity()*sizeof(Cell);
    stats[3]=m.expiry_references;stats[4]=m.window_excluded;stats[5]=m.window_retired;
    stats[6]=m.strips.size();stats[7]=m.expiration.size();
}
int64_t surface_storage_bytes(void* ptr) { return static_cast<Map*>(ptr)->cells.capacity()*sizeof(Cell); }
void surface_delete(void* ptr) { delete static_cast<Map*>(ptr); }
// Version-bound temporary paging state; not a portable archival format.
int surface_write(void* ptr,const char* path) {
    Map& m=*static_cast<Map*>(ptr);std::ofstream f(path,std::ios::binary|std::ios::trunc);
    uint64_t header[6]={0x5355524641434532ULL,sizeof(Cell),m.count,m.seen.size(),m.next,m.peak};
    f.write(reinterpret_cast<char*>(header),sizeof(header));
    f.write(reinterpret_cast<char*>(&m.last),sizeof(m.last));
    for(const auto& c:m.cells) if(c.live) f.write(reinterpret_cast<const char*>(&c),sizeof(Cell));
    for(auto id:m.seen) f.write(reinterpret_cast<char*>(&id),sizeof(id));
    f.flush();return f.good()?0:-1;
}
int surface_read(void* ptr,const char* path) {
    Map& m=*static_cast<Map*>(ptr);std::ifstream f(path,std::ios::binary);
    uint64_t h[6]{};f.read(reinterpret_cast<char*>(h),sizeof(h));
    if(!f.good() || h[0]!=0x5355524641434532ULL || h[1]!=sizeof(Cell) || h[2]>m.capacity) return -1;
    Map loaded;loaded.archive=m.archive;loaded.capacity=m.capacity;
    loaded.next=h[4];loaded.peak=h[5];loaded.count=h[2];
    f.read(reinterpret_cast<char*>(&loaded.last),sizeof(loaded.last));
    loaded.cells.reserve(h[2]+std::max<uint64_t>(64,h[2]/10));loaded.cells.resize(h[2]);
    for(size_t i=0;i<h[2];++i) {
        auto& c=loaded.cells[i];f.read(reinterpret_cast<char*>(&c),sizeof(Cell));
        if(!f.good() || !c.live) return -1;
        loaded.voxels[c.key].push_back(i);
        loaded.index_cell(i);
    }
    for(size_t i=0;i<h[3];++i) {uint64_t id;f.read(reinterpret_cast<char*>(&id),sizeof(id));loaded.seen.insert(id);}
    if(!f.good()) return -1;
    if(!loaded.archive) {
        std::map<std::pair<double,uint64_t>,Map::Expiration> grouped;
        for(size_t i=0;i<loaded.cells.size();++i) {
            const auto& c=loaded.cells[i];
            for(int source=0;source<2;++source) if(c.obs[source]>=0) {
                auto k=std::make_pair(c.time[source],(static_cast<uint64_t>(source)<<62)|static_cast<uint64_t>(c.obs[source]));
                auto [it,inserted]=grouped.try_emplace(k,Map::Expiration{source,c.obs[source],{}});
                it->second.ids.push_back(i);++loaded.expiry_references;
            }
        }
        for(auto& entry:grouped) loaded.expiration.emplace(entry.first.first,std::move(entry.second));
    }
    m=std::move(loaded);return 0;
}
// result: inserted, updated, duplicate/out-of-order, map-capacity.
static int ingest_impl(void* ptr,const double* xyz,const void* probability,bool single,int64_t n,
                   int source,int64_t obs,double stamp,double now,int registered,int64_t* result) {
    Map& m=*static_cast<Map*>(ptr);
    for(int j=0;j<4;++j) result[j]=0;
    if(stamp>now) return 1;
    if(!m.expire(now)) return -1;
    if(now-stamp>30) return 2;
    uint64_t identity=((uint64_t)source<<62)|(uint64_t)obs;
    if(m.seen.count(identity)) return 3;
    if(!registered) return 4;
    m.seen.insert(identity);
    Map::Expiration expiry{source,obs,{}};
    if(!m.archive) expiry.ids.reserve(n);
    std::vector<std::pair<size_t,int64_t>> updates;updates.reserve(n);
    // Voxel-local association is independent across keys. Plan in parallel,
    // then commit in original ray order, preserving region ids, free-slot order,
    // first-point ownership, duplicate rules and the exact capacity behavior.
    struct Choice {size_t index=SIZE_MAX;int64_t seed=-1;};
    std::vector<Choice> choices;
    std::vector<size_t> seed_slot;
    const bool parallel_association=n>10000 && m.count+static_cast<size_t>(n)<=m.capacity;
    if(parallel_association) {
        std::vector<std::pair<uint64_t,int64_t>> order(n);
        #pragma omp parallel for num_threads(4) schedule(static)
        for(int64_t p=0;p<n;++p)order[p]={key(xyz[3*p],xyz[3*p+1],xyz[3*p+2]),p};
        std::sort(order.begin(),order.end()); // ties retain original ray order
        std::vector<size_t> groups{0};
        for(size_t i=1;i<order.size();++i)if(order[i].first!=order[i-1].first)groups.push_back(i);
        groups.push_back(order.size());choices.resize(n);seed_slot.resize(n);
        const auto& voxels=m.voxels;
        #pragma omp parallel for num_threads(4) schedule(static)
        for(int64_t group=0;group<static_cast<int64_t>(groups.size())-1;++group) {
            const auto it=voxels.find(order[groups[group]].first);
            std::vector<int64_t> fresh;
            for(size_t row=groups[group];row<groups[group+1];++row) {
                const int64_t p=order[row].second;const double* x=xyz+3*p;
                if(m.has_window && !(x[0]>=m.window[0] && x[1]>=m.window[1] && x[0]<m.window[2] && x[1]<m.window[3]))continue;
                double minimum=INFINITY;Choice best;
                if(it!=voxels.end())for(size_t id:it->second) {
                    const auto& c=m.navigation[id];double d=0;
                    for(int j=0;j<3;++j)d+=(c.xyz[j]-x[j])*(c.xyz[j]-x[j]);
                    if(std::sqrt(d)<=.1 && d<minimum && (!m.layered || std::abs(c.xyz[2]-x[2])<=m.layer_tolerance)){minimum=d;best.index=id;}
                }
                for(int64_t seed:fresh) {
                    const double* y=xyz+3*seed;double d=0;
                    for(int j=0;j<3;++j)d+=(y[j]-x[j])*(y[j]-x[j]);
                    if(std::sqrt(d)<=.1 && d<minimum && (!m.layered || std::abs(y[2]-x[2])<=m.layer_tolerance)){minimum=d;best.index=SIZE_MAX;best.seed=seed;}
                }
                if(minimum==INFINITY){best.seed=p;fresh.push_back(p);}
                choices[p]=best;
            }
        }
    }
    for(int64_t p=0;p<n;++p) {
        const double* x=xyz+3*p;uint64_t k=key(x[0],x[1],x[2]);
        if(m.has_window && !(x[0]>=m.window[0] && x[1]>=m.window[1] && x[0]<m.window[2] && x[1]<m.window[3])) {
            ++m.window_excluded;continue;
        }
        size_t chosen=SIZE_MAX;double minimum=INFINITY;
        if(parallel_association){
            const auto& choice=choices[p];chosen=choice.seed<0?choice.index:(choice.seed==p?SIZE_MAX:seed_slot[choice.seed]);
        }else{
            auto it=m.voxels.find(k);
            if(it!=m.voxels.end())for(size_t id:it->second){
                const auto& c=m.navigation[id];double d=0;
                for(int j=0;j<3;++j)d+=(c.xyz[j]-x[j])*(c.xyz[j]-x[j]);
                if(std::sqrt(d)<=.1 && d<minimum && (!m.layered || std::abs(c.xyz[2]-x[2])<=m.layer_tolerance)){chosen=id;minimum=d;}
            }
        }
        bool inserted=chosen==SIZE_MAX;
        if(inserted) {
            if(m.count>=m.capacity) {++result[3];continue;}
            if(m.free.empty()) {
                chosen=m.cells.size();
                if(m.archive && m.cells.size()==m.cells.capacity()) m.cells.reserve(m.cells.size()+std::max<size_t>(64,m.cells.size()/10));
                m.cells.emplace_back();
            }
            else {chosen=m.free.back();m.free.pop_back();m.cells[chosen]=Cell();}
            auto& c=m.cells[chosen];c.live=true;c.key=k;c.region=m.next++;
            std::copy(x,x+3,c.xyz.begin());m.index_cell(chosen);
            m.voxels[k].push_back(chosen);
            ++m.count;m.peak=std::max(m.peak,m.count);
        }
        if(parallel_association && inserted)seed_slot[p]=chosen;
        auto& c=m.cells[chosen];
        if(c.obs[source]>=0 && (c.obs[source]==obs || stamp<=c.time[source])) {++result[2];continue;}
        if(c.obs[source]<0)c.evidence_count[source]=0.;
        c.time[source]=stamp;c.obs[source]=obs;m.navigation[chosen].dirty=true;
        updates.emplace_back(chosen,p);
        if(!m.archive) expiry.ids.push_back(chosen);
        ++result[inserted?0:1];
    }
    // Association, insertion order and first-point ownership stay serial.
    // Each accepted (surface,source) occurs once in this observation, so its
    // independent 24-class normalization/write can run concurrently. Join
    // before returning; map callers retain the single-owner contract.
    #pragma omp parallel for num_threads(4) schedule(static) if(updates.size()>10000)
    for(int64_t u=0;u<static_cast<int64_t>(updates.size());++u) {
        auto& c=m.cells[updates[u].first];const int64_t p=updates[u].second;
        double converted[24];const double* q;
        if(single) {for(int j=0;j<24;++j) converted[j]=static_cast<const float*>(probability)[24*p+j];q=converted;}
        else q=static_cast<const double*>(probability)+24*p;
        double sum=0;for(int j=0;j<24;++j) sum+=q[j];
        const double count=c.evidence_count[source];
        const double strength=m.input_strength?m.input_strength[p]:1.;
        for(int j=0;j<24;++j) {
            const double value=q[j]/sum;
            if(m.fusion_mode==1 && count>0)c.prob[source][j]=.5*c.prob[source][j]+.5*value;
            else if((m.fusion_mode==2 || m.fusion_mode==7) && count>0)
                c.prob[source][j]=(count*c.prob[source][j]+strength*value)/(count+strength);
            else c.prob[source][j]=value;
        }
        c.evidence_count[source]=m.layered?strength:count+strength;
        c.context[source]=m.input_context?m.input_context[p]:0;
        if(m.layered) {
            auto& provenance=m.provenance[updates[u].first];
            std::copy(xyz+3*p,xyz+3*p+3,provenance.xyz[source]);
            if(m.input_metrics)std::copy(m.input_metrics+7*p,m.input_metrics+7*p+7,provenance.metrics[source]);
            else {std::fill(provenance.metrics[source],provenance.metrics[source]+7,0.);provenance.metrics[source][5]=NAN;}
        }
    }
    if(!expiry.ids.empty()) {
        m.expiry_references+=expiry.ids.size();m.expiration.emplace(stamp,std::move(expiry));
    }
    return 0;
}
int surface_ingest(void* ptr,const double* xyz,const double* probability,int64_t n,
                   int source,int64_t obs,double stamp,double now,int registered,int64_t* result) {
    return ingest_impl(ptr,xyz,probability,false,n,source,obs,stamp,now,registered,result);
}
// Validate the complete packet before mutating the map. Network float32 values
// are widened only for the selected surface; accumulation remains float64.
int surface_ingest_float(void* ptr,const double* xyz,const float* probability,int64_t n,
                   int source,int64_t obs,double stamp,double now,int registered,int64_t* result) {
    int invalid=0;
    #pragma omp parallel for num_threads(4) schedule(static) reduction(|:invalid) if(n>10000)
    for(int64_t i=0;i<n;++i) {
        for(int j=0;j<3;++j) if(!std::isfinite(xyz[3*i+j])) invalid=1;
        double sum=0.;
        for(int j=0;j<24;++j) {
            double q=probability[24*i+j];if(!std::isfinite(q) || q<0.) invalid=1;sum+=q;
        }
        if(!std::isfinite(sum) || std::abs(sum-1.)>1.001e-5) invalid=1;
    }
    if(invalid) return -2;
    return ingest_impl(ptr,xyz,probability,true,n,source,obs,stamp,now,registered,result);
}
int64_t surface_count(void* ptr,double now) {
    auto& m=*static_cast<Map*>(ptr);if(!m.expire(now)) return -1;return m.count;
}
int64_t surface_peak(void* ptr) {return static_cast<Map*>(ptr)->peak;}
int surface_query(void* ptr,double now,const int64_t* keys,int64_t n,double* probability,int64_t* counts) {
    Map& m=*static_cast<Map*>(ptr);if(!m.expire(now)) return -1;
    for(int64_t i=0;i<n;++i) {
        uint64_t k=((uint64_t)(keys[3*i]+1048576)*2097152+(uint64_t)(keys[3*i+1]+1048576))*2097152+(uint64_t)(keys[3*i+2]+1048576);
        counts[i]=0;for(int j=0;j<24;++j) probability[24*i+j]=0;
        auto it=m.voxels.find(k);if(it==m.voxels.end()) continue;
        for(size_t id:it->second) {
            const auto& c=m.cells[id];int active=(c.obs[0]>=0)+(c.obs[1]>=0);
            if(!c.live || !active) continue;
            ++counts[i];
            if(m.fusion_mode || m.layered) {
                double q[24];research_probability(m,c,now,q);
                for(int j=0;j<24;++j)probability[24*i+j]+=q[j];
                continue;
            }
            double reliability[2]{};
            for(int s=0;s<2;++s) if(c.obs[s]>=0)
                reliability[s]=std::pow(2.,-((m.archive ? std::max(c.time[0],c.time[1]) : now)-c.time[s])/10.);
            for(int j=0;j<24;++j) {
                double value=0;
                for(int s=0;s<2;++s) if(c.obs[s]>=0) {
                    double r=reliability[s];
                    value+=(c.prob[s][j]*r+(1-r)/24.)/active;
                }
                probability[24*i+j]+=value;
            }
        }
        if(counts[i]) for(int j=0;j<24;++j) probability[24*i+j]/=counts[i];
    }
    return 0;
}
// Read-only archive queries do not need to reconstruct a Map and its hash
// index, nor evict useful update tiles. Files are atomically published by the
// single owning archive. Cell order is the original append order (no expiry).
int surface_query_archive_file(const char* path,double now,const int64_t* keys,int64_t n,
                               double* probability,int64_t* counts) {
    int fd=open(path,O_RDONLY);if(fd<0) return -1;
    struct stat st{};
    if(fstat(fd,&st)!=0 || st.st_size<56) {close(fd);return -2;}
    size_t bytes=static_cast<size_t>(st.st_size);
    void* raw=mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0);close(fd);
    if(raw==MAP_FAILED) return -3;
    auto finish=[&](int result){munmap(raw,bytes);return result;};
    const auto* h=static_cast<const uint64_t*>(raw);
    const double last=*reinterpret_cast<const double*>(h+6);
    if(h[0]!=0x5355524641434532ULL || h[1]!=sizeof(Cell) ||
       h[2]>(bytes-56)/sizeof(Cell) ||
       h[3]!=(bytes-56-h[2]*sizeof(Cell))/sizeof(uint64_t) ||
       (bytes-56-h[2]*sizeof(Cell))%sizeof(uint64_t) ||
       !std::isfinite(now) || now<last) return finish(-4);
    std::unordered_map<uint64_t,std::vector<int64_t>> wanted;
    for(int64_t i=0;i<n;++i) {
        uint64_t k=((uint64_t)(keys[3*i]+1048576)*2097152+(uint64_t)(keys[3*i+1]+1048576))*2097152+(uint64_t)(keys[3*i+2]+1048576);
        wanted[k].push_back(i);counts[i]=0;
        for(int j=0;j<24;++j) probability[24*i+j]=0;
    }
    const auto* cells=reinterpret_cast<const Cell*>(static_cast<const char*>(raw)+56);
    for(uint64_t id=0;id<h[2];++id) {
        const auto& c=cells[id];if(!c.live) return finish(-5);
        auto it=wanted.find(c.key);if(it==wanted.end()) continue;
        int active=(c.obs[0]>=0)+(c.obs[1]>=0);if(!active) continue;
        double reliability[2]{};
        for(int s=0;s<2;++s) if(c.obs[s]>=0)
            reliability[s]=std::pow(2.,-(std::max(c.time[0],c.time[1])-c.time[s])/10.);
        for(auto i:it->second) ++counts[i];
        for(int j=0;j<24;++j) {
            double value=0;
            for(int s=0;s<2;++s) if(c.obs[s]>=0) {
                double r=reliability[s];value+=(c.prob[s][j]*r+(1-r)/24.)/active;
            }
            for(auto i:it->second) probability[24*i+j]+=value;
        }
    }
    for(int64_t i=0;i<n;++i) if(counts[i])
        for(int j=0;j<24;++j) probability[24*i+j]/=counts[i];
    return finish(0);
}
static int64_t snapshot_impl(void* ptr,double now,double* xyz,double* prob,double* times,
                         int64_t* obs,uint64_t* region,const double* bounds) {
    Map& m=*static_cast<Map*>(ptr);if(!m.expire(now)) return -1;
    int64_t i=0;
    m.visit(bounds,[&](const Cell& c) {
        std::copy(c.xyz.begin(),c.xyz.end(),xyz+3*i);region[i]=c.region;
        int active=(c.obs[0]>=0)+(c.obs[1]>=0);
        for(int j=0;j<24;++j) prob[24*i+j]=0;
        for(int s=0;s<2;++s) {
            times[2*i+s]=c.obs[s]>=0?c.time[s]:NAN;obs[2*i+s]=c.obs[s];
            if(c.obs[s]<0) continue;
            double reliability=std::pow(2.,-((m.archive ? std::max(c.time[0],c.time[1]) : now)-c.time[s])/10.);
            for(int j=0;j<24;++j) prob[24*i+j]+=(c.prob[s][j]*reliability+(1-reliability)/24.)/active;
        }
        if(m.fusion_mode || m.layered)research_probability(m,c,now,prob+24*i);
        ++i;
    });
    return i;
}
int64_t surface_snapshot(void* ptr,double now,double* xyz,double* prob,double* times,
                         int64_t* obs,uint64_t* region) {
    return snapshot_impl(ptr,now,xyz,prob,times,obs,region,nullptr);
}
int64_t surface_snapshot_xy(void* ptr,double now,double* xyz,double* prob,double* times,
                            int64_t* obs,uint64_t* region,const double* bounds) {
    return snapshot_impl(ptr,now,xyz,prob,times,obs,region,bounds);
}
int64_t surface_navigation(void* ptr,double now,const double* bounds,const double* weights,
                           double* xyz,double* costs,int64_t* labels,uint8_t* sources) {
    Map& m=*static_cast<Map*>(ptr);if(!m.expire(now)) return -1;
    int64_t i=0;
    m.visit(bounds,[&](const Cell& c) {
        std::copy(c.xyz.begin(),c.xyz.end(),xyz+3*i);
        int active=(c.obs[0]>=0)+(c.obs[1]>=0);
        double probability[24]{};
        for(int s=0;s<2;++s) {
            sources[2*i+s]=c.obs[s]>=0;
            if(c.obs[s]<0) continue;
            double r=std::pow(2.,-((m.archive?std::max(c.time[0],c.time[1]):now)-c.time[s])/10.);
            for(int j=0;j<24;++j) probability[j]+=(c.prob[s][j]*r+(1-r)/24.)/active;
        }
        labels[i]=0;costs[i]=0;
        if(m.fusion_mode || m.layered)research_probability(m,c,now,probability);
        for(int j=0;j<24;++j) {
            if(probability[j]>probability[labels[i]]) labels[i]=j;
            costs[i]+=probability[j]*weights[j];
        }
        ++i;
    });
    return i;
}
// Labels are invariant under common decay toward the uniform distribution.
// Cache the weighted cost at the newest source time; refresh only changed
// surfaces. Full probabilities stay in Cell for semantic map queries.
int64_t surface_navigation_cached(void* ptr,double now,const double* bounds,const double* weights,
        double* xyz,double* costs,int64_t* labels,uint8_t* sources) {
    Map& m=*static_cast<Map*>(ptr);if(!m.expire(now)) return -1;
    if(!m.navigation_weights_ready || !std::equal(weights,weights+24,m.navigation_weights.begin())) {
        std::copy(weights,weights+24,m.navigation_weights.begin());m.uniform_cost=0.;
        for(int j=0;j<24;++j) m.uniform_cost+=weights[j]/24.;
        for(auto& summary:m.navigation) summary.dirty=true;
        m.navigation_weights_ready=true;
    }
    std::vector<size_t> selected;
    selected.reserve(bounds?m.window_capacity(bounds):m.count);
    m.visit_index(bounds,[&](size_t index){selected.push_back(index);});
    const int64_t out=selected.size();
    uint64_t rebuilds=0,hits=0;
    #pragma omp parallel for num_threads(4) schedule(static) reduction(+:rebuilds,hits) if(out>10000)
    for(int64_t row=0;row<out;++row) {
        const size_t index=selected[row];
        auto& summary=m.navigation[index];
        if(summary.dirty) {
            const auto& c=m.cells[index];const int active=(c.obs[0]>=0)+(c.obs[1]>=0);
            summary.reference=std::max(c.time[0],c.time[1]);double probability[24]{};
            for(int source=0;source<2;++source) {
                summary.active[source]=c.obs[source]>=0;
                if(c.obs[source]<0) continue;
                const double r=std::pow(2.,-(summary.reference-c.time[source])/10.);
                for(int j=0;j<24;++j) probability[j]+=(c.prob[source][j]*r+(1-r)/24.)/active;
            }
            summary.label=0;double cost=0.;
            if(m.fusion_mode || m.layered)research_probability(m,c,summary.reference,probability);
            for(int j=0;j<24;++j) {
                if(probability[j]>probability[summary.label]) summary.label=j;
                cost+=probability[j]*weights[j];
            }
            summary.cost_delta=cost-m.uniform_cost;summary.dirty=false;++rebuilds;
        } else ++hits;
        std::copy(summary.xyz.begin(),summary.xyz.end(),xyz+3*row);
        costs[row]=m.uniform_cost+summary.cost_delta*std::pow(2.,-(m.archive?0.:now-summary.reference)/10.);
        labels[row]=summary.label;sources[2*row]=summary.active[0];sources[2*row+1]=summary.active[1];
    }
    m.navigation_rebuilds+=rebuilds;m.navigation_hits+=hits;
    return out;
}
void surface_navigation_stats(void* ptr,int64_t* stats) {
    const auto& m=*static_cast<Map*>(ptr);
    stats[0]=m.navigation.capacity()*sizeof(NavigationCell);
    stats[1]=m.navigation_rebuilds;stats[2]=m.navigation_hits;
}

}
