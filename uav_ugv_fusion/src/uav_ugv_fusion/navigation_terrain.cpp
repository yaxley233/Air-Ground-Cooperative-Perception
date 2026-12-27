// Batched execution of the existing 16-neighbour, three-iteration plane fit.
// Neighbour selection remains scipy cKDTree. No sampling or threshold changes.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

static void solve3(double a[3][3], double b[3], double result[3]) {
    // Partial pivoting, as used by the dense reference solve. The reference
    // diagonal ridge keeps even unsupported/collinear neighbourhoods solvable.
    for (int col=0;col<3;++col) {
        int pivot=col;
        for(int row=col+1;row<3;++row)
            if(std::abs(a[row][col])>std::abs(a[pivot][col])) pivot=row;
        if(pivot!=col) {
            for(int j=0;j<3;++j) std::swap(a[col][j],a[pivot][j]);
            std::swap(b[col],b[pivot]);
        }
        for(int row=col+1;row<3;++row) {
            const double ratio=a[row][col]/a[col][col];
            for(int j=col+1;j<3;++j) a[row][j]-=ratio*a[col][j];
            b[row]-=ratio*b[col];a[row][col]=0.;
        }
    }
    for(int row=2;row>=0;--row) {
        double value=b[row];
        for(int j=row+1;j<3;++j) value-=a[row][j]*result[j];
        result[row]=value/a[row][row];
    }
}

extern "C" int terrain_fit(const double* points,const double* query,
        const double* distance,const int64_t* ids,int64_t count,int neighbours,
        double radius,double inlier,double rms_limit,int workers,
        double* height,double* slope,double* residual,uint8_t* support,
        int32_t* anchors,double* coefficients) {
    if(count<0 || neighbours<1 || neighbours>16) return -1;
    #pragma omp parallel for num_threads(workers) if(workers>1 && count>1024)
    for(int64_t row=0;row<count;++row) {
        double design[16][3],values[16],base[16],weight[16],error[16];
        for(int k=0;k<neighbours;++k) {
            const int64_t id=ids[row*neighbours+k];
            const double d=distance[row*neighbours+k];
            design[k][0]=points[3*id]-query[2*row];
            design[k][1]=points[3*id+1]-query[2*row+1];
            design[k][2]=1.;values[k]=-points[3*id+2];
            base[k]=(d<=radius?1.:0.)/std::pow(std::max(d,.2),2.);
            weight[k]=base[k];
        }
        double normal[3][3]{},rhs[3]{},fit[3]{};
        for(int iteration=0;iteration<3;++iteration) {
            for(int a=0;a<3;++a) {
                rhs[a]=0.;
                for(int b=0;b<3;++b) normal[a][b]=0.;
            }
            for(int k=0;k<neighbours;++k)
                for(int a=0;a<3;++a) {
                    rhs[a]+=design[k][a]*(weight[k]*values[k]);
                    for(int b=0;b<3;++b)
                        normal[a][b]+=design[k][a]*(weight[k]*design[k][b]);
                }
            double regularized[3][3],right[3];
            for(int a=0;a<3;++a) {
                right[a]=rhs[a];
                for(int b=0;b<3;++b)
                    regularized[a][b]=normal[a][b]+(a==b?1e-8:0.);
            }
            solve3(regularized,right,fit);
            for(int k=0;k<neighbours;++k) {
                error[k]=values[k]-(design[k][0]*fit[0]+design[k][1]*fit[1]+fit[2]);
                if(iteration<2) weight[k]=base[k]*(std::abs(error[k])<=inlier);
            }
        }
        int n=0;double mass=0.,square_error=0.;
        for(int k=0;k<neighbours;++k) {
            n+=weight[k]>0.;mass+=weight[k];square_error+=weight[k]*error[k]*error[k];
        }
        const double rms=std::sqrt(square_error/std::max(mass,1e-12));
        const double spread=.5*(normal[0][0]+normal[1][1]-
            std::hypot(normal[0][0]-normal[1][1],2.*normal[1][0]));
        const bool valid=n>=6 && rms<=rms_limit && spread>.05;
        anchors[row]=n;support[row]=valid;residual[row]=rms;
        slope[row]=std::hypot(fit[0],fit[1]);
        height[row]=valid?fit[2]:std::numeric_limits<double>::quiet_NaN();
        for(int a=0;a<3;++a) coefficients[3*row+a]=fit[a];
    }
    return 0;
}

// Exact cell minima and first lowest-return index, without per-point temporary
// integer coordinates or repeated NumPy indexed reductions.
extern "C" int terrain_bounds(const double* xyz,int64_t count,double cell,int64_t* bounds) {
    if(count<=0 || cell<=0.) return -1;
    for(int axis=0;axis<2;++axis) bounds[axis]=bounds[axis+2]=static_cast<int64_t>(std::floor(xyz[axis]/cell));
    for(int64_t i=1;i<count;++i) for(int axis=0;axis<2;++axis) {
        const auto v=static_cast<int64_t>(std::floor(xyz[3*i+axis]/cell));
        bounds[axis]=std::min(bounds[axis],v);bounds[axis+2]=std::max(bounds[axis+2],v);
    }
    return 0;
}
extern "C" int terrain_lower(const double* xyz,int64_t count,double cell,const int64_t* bounds,double* surface,int64_t* first) {
    const auto ny=bounds[3]-bounds[1]+1;
    for(int64_t i=0;i<count;++i) {
        const auto x=static_cast<int64_t>(std::floor(xyz[3*i]/cell))-bounds[0];
        const auto y=static_cast<int64_t>(std::floor(xyz[3*i+1]/cell))-bounds[1];
        const auto index=x*ny+y;const auto height=-xyz[3*i+2];
        if(height<surface[index]) {surface[index]=height;first[index]=i;}
    }
    return 0;
}

// Each point is processed in the original export order. Float32 accumulation
// and height storage retain the reference indexed-reduction rounding order.
extern "C" int terrain_grid(const double* xyz,const double* cost,const int32_t* label,
        const uint8_t* active,int64_t count,const double* origin,double cell,int n,
        const double* coeff,const uint8_t* support,const uint8_t* classes,
        const double* parameters,int rule,uint32_t minimum,
        float* sums,float* low_count,uint32_t* candidates,float* maximum,
        uint32_t* hard_count,uint32_t* source_count,uint8_t* blocked) {
    const int size=n*n;std::vector<int> cells(count,-1);std::vector<uint8_t> candidate(count,0);
    const double step=parameters[0],car=parameters[1],rigid=parameters[2],soft=parameters[3],single=parameters[4];
    for(int64_t i=0;i<count;++i) {
        const int x=static_cast<int>(std::floor((xyz[3*i]-origin[0])/cell));
        const int y=static_cast<int>(std::floor((xyz[3*i+1]-origin[1])/cell));
        if(x<0 || x>=n || y<0 || y>=n) return -1;
        const int index=x*n+y;cells[i]=index;
        if(!support[index]) continue;
        const double dx=xyz[3*i]-(origin[0]+(x+.5)*cell),dy=xyz[3*i+1]-(origin[1]+(y+.5)*cell);
        const double ground=coeff[3*index+2]+(coeff[3*index]*dx+coeff[3*index+1]*dy);
        const double hag=-xyz[3*i+2]-ground;const int cls=label[i];
        if(cls<0 || cls>=24) return -2;
        if(hag>=-.15 && hag<=step) {sums[index]=static_cast<float>(static_cast<double>(sums[index])+cost[i]);low_count[index]+=1.f;}
        bool is_candidate=hag>step && hag<car && !classes[cls];
        if(rule>=1) {
            bool rigid_low=classes[24+cls] && hag>rigid && hag<car;
            bool bounded_soft=(cls==13 || cls==16 || cls==17) && hag>soft && hag<car;
            if(rule==2 && classes[48+cls]) {is_candidate=false;rigid_low=false;bounded_soft=false;}
            is_candidate=is_candidate || rigid_low || bounded_soft;
        }
        if(is_candidate) {candidate[i]=1;++candidates[index];maximum[index]=static_cast<float>(std::max(static_cast<double>(maximum[index]),hag));}
    }
    for(int64_t i=0;i<count;++i) if(candidate[i]) {
        const int index=cells[i];
        if(candidates[index]<minimum && maximum[index]<single) continue;
        blocked[index]=1;++hard_count[label[i]*size+index];
        if(active) {
            const int source=active[2*i] && active[2*i+1]?2:(active[2*i+1]?1:0);
            ++source_count[source*size+index];
        }
    }
    return 0;
}
